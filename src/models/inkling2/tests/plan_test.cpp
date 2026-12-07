// Decode-path plan (hip/fast_plan.hpp), BF16 launch plan (hip/fast_bf16.hpp)
// and DSpark layout checks (dspark_layout.hpp). Host only: no GPU, no model
// files (I7A-DESIGN.md section 6).

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <gufo/ext/gguf_reader.hpp>
#include <map>
#include <optional>
#include <string>
#include <vector>

#include "src/core/quant/mxfp8.hpp"
#include "src/core/speculative/draft_vocabulary.hpp"
#include "src/models/inkling2/dspark_layout.hpp"
#include "src/models/inkling2/dspark_shape.hpp"
#include "src/models/inkling2/hip/fast_bf16.hpp"
#include "src/models/inkling2/hip/fast_plan.hpp"
#include "src/models/inkling2/tests/gguf_builder.hpp"
#include "src/models/inkling2/weights.hpp"

namespace {

using namespace gufo::models::inkling2;
namespace fs = gufo::models::inkling2::fast;
using gufo::core::GgmlType;

int g_failures = 0;

#define CHECK(cond)                                                         \
  do {                                                                      \
    if (!(cond)) {                                                          \
      std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, \
                   #cond);                                                  \
      ++g_failures;                                                         \
    }                                                                       \
  } while (false)

bool IsGlobal(int il) {
  return il % 6 == 5;
}

/// A layout: dense matrices `dense`, small projections `small`, experts of
/// layers 0-19 `lo` and 20-23 `hi`.
std::array<fs::LayerTypes, 24> Layout(int dense, int small, int lo, int hi) {
  std::array<fs::LayerTypes, 24> t{};
  for (int il = 0; il < 24; ++il) {
    auto& l = t[il];
    l.global = IsGlobal(il);
    l.q = l.k = l.v = l.gate = l.rel = l.out = dense;
    l.sink = small;
    l.kconv = l.vconv = l.global ? small : fs::kPlanNone;
    l.gate_up = l.down = il < 20 ? lo : hi;
  }
  return t;
}

fs::DecodePlan Plan(const std::array<fs::LayerTypes, 24>& t, int head) {
  return fs::PlanDecode(t, head, 2304, 1152, 24);
}

// Our official conversion (and Unsloth's UD-Q8_K_XL, the same tensors): BF16
// dense, sink and conv taps, NVFP4 experts 0-19, BF16 experts 20-23, BF16
// head. Every layer takes the BF16 tier except the NVFP4 experts.
void TestOfficialLayout() {
  const auto p =
      Plan(Layout(fs::kPlanBF16, fs::kPlanBF16, fs::kPlanNvfp4, fs::kPlanBF16),
           fs::kPlanBF16);
  CHECK(p.batch_capable);
  CHECK(p.head_bf16 && !p.head_fast);
  for (int il = 0; il < 24; ++il) {
    const auto& f = p.layer[il];
    CHECK(!f.proj && f.bproj && f.tiny && f.btiny);
    CHECK(!f.oproj && f.boproj);
    if (il < 20) {
      CHECK(f.moe == fs::kPlanMoeNvfp4 && !f.bmoe);
    } else {
      CHECK(f.moe == fs::kPlanMoeNone && f.bmoe);
    }
  }
}

// The native MXFP8 conversion: as the official layout, with MXFP8 experts
// 20-23 in the BF16 tier (bmx).
void TestMxfp8Layout() {
  const auto p =
      Plan(Layout(fs::kPlanBF16, fs::kPlanBF16, fs::kPlanNvfp4, fs::kPlanMxfp8),
           fs::kPlanBF16);
  CHECK(p.batch_capable);
  for (int il = 0; il < 24; ++il) {
    const auto& f = p.layer[il];
    CHECK(f.bproj && f.boproj && f.btiny);
    if (il < 20)
      CHECK(f.moe == fs::kPlanMoeNvfp4 && !f.bmoe && !f.bmx);
    else
      CHECK(f.moe == fs::kPlanMoeNone && f.bmoe && f.bmx);
  }
  // BF16 experts are not MXFP8; mixed gate/up and down are neither.
  const auto b =
      Plan(Layout(fs::kPlanBF16, fs::kPlanBF16, fs::kPlanNvfp4, fs::kPlanBF16),
           fs::kPlanBF16);
  CHECK(b.layer[20].bmoe && !b.layer[20].bmx);
  auto t = Layout(fs::kPlanBF16, fs::kPlanBF16, fs::kPlanNvfp4, fs::kPlanMxfp8);
  t[22].down = fs::kPlanBF16;
  const auto m = Plan(t, fs::kPlanBF16);
  CHECK(!m.batch_capable && !m.layer[22].bmoe && !m.layer[22].bmx);
}

// mxfp8.hpp against an independent decode (E4M3 by its definition, times
// 2^(e - 127) in double, then the BF16 bits of the exactly representable
// float) for every non-NaN code and every exponent of the valid range.
void TestMxfp8Decode() {
  int bad = 0;
  for (std::uint32_t e = gufo::quant::kMx8MinExponent;
       e <= gufo::quant::kMx8MaxExponent; ++e) {
    for (std::uint32_t q = 0; q < 256; ++q) {
      if ((q & 0x7Fu) == 0x7Fu)
        continue;  // NaN
      const std::uint32_t x = (q >> 3) & 15u, m = q & 7u;
      const double mag = x == 0 ? m * std::ldexp(1.0, -9)
                                : (1.0 + m / 8.0) * std::ldexp(1.0, int(x) - 7);
      const double v =
          ((q & 0x80u) ? -mag : mag) * std::ldexp(1.0, int(e) - 127);
      const float f = static_cast<float>(v);
      std::uint32_t bits = 0;
      std::memcpy(&bits, &f, 4);
      const bool exact = static_cast<double>(f) == v && (bits & 0xFFFFu) == 0;
      // every value of the range is a normal BF16 or zero
      const bool normal = mag == 0 || ((bits >> 23) & 0xFFu) != 0;
      if (!exact || !normal || gufo::quant::Mx8Bf16(q, e) != bits >> 16) {
        if (bad++ < 5)
          std::fprintf(stderr,
                       "Mx8Bf16(0x%02x, %u) = 0x%04x, expected 0x%04x\n", q, e,
                       gufo::quant::Mx8Bf16(q, e), bits >> 16);
      }
    }
  }
  CHECK(bad == 0);
  // the packed pairs keep the element order of a BF16 row
  const std::uint32_t w = 0x38B04000u;  // codes 0x00, 0x40, 0xB0, 0x38
  CHECK(gufo::quant::Mx8Bf16Pair(w, 0, 120) ==
        (gufo::quant::Mx8Bf16(0x00, 120) | gufo::quant::Mx8Bf16(0x40, 120)
                                               << 16));
  CHECK(gufo::quant::Mx8Bf16Pair(w, 1, 120) ==
        (gufo::quant::Mx8Bf16(0xB0, 120) | gufo::quant::Mx8Bf16(0x38, 120)
                                               << 16));
  // -0 keeps its sign
  CHECK(gufo::quant::Mx8Bf16(0x80, 115) == 0x8000u &&
        gufo::quant::Mx8Bf16(0x00, 115) == 0u);
}

// QuantizeBf16ToQ8_0 against llama.cpp's reference rule written with the
// compiler's own FP16 conversion (round to nearest even) and roundf, on
// blocks of every magnitude (FP16 subnormal scales included), zeros and ties.
void TestDraftQ8() {
  std::vector<std::uint16_t> src;
  std::uint32_t state = 12345;
  for (int b = 0; b < 4000; ++b) {
    const int ex = 90 + b % 60;  // amax from 2^-37 to 2^22
    for (int j = 0; j < 32; ++j) {
      state = state * 1664525u + 1013904223u;
      std::uint32_t bits = (state >> 9 & 0x7Fu) |
                           (static_cast<std::uint32_t>(ex - (j % 5)) << 7);
      if (state & 0x80000000u)
        bits |= 0x8000u;
      if (b % 97 == 0)
        bits = 0;  // an all-zero block
      src.push_back(static_cast<std::uint16_t>(bits));
    }
  }
  const std::uint64_t n = src.size();
  std::vector<std::uint8_t> got(Q8_0Bytes(n));
  QuantizeBf16ToQ8_0(src.data(), n, got.data());
  int bad = 0;
  for (std::uint64_t b = 0; b < n / 32; ++b) {
    float x[32], amax = 0;
    for (int j = 0; j < 32; ++j) {
      const std::uint32_t u = static_cast<std::uint32_t>(src[b * 32 + j]) << 16;
      std::memcpy(&x[j], &u, 4);
      amax = std::max(amax, std::fabs(x[j]));
    }
    const float d = amax / 127;
    const float id = d ? 1.0f / d : 0.0f;
    const _Float16 h = static_cast<_Float16>(d);
    std::uint8_t want[34];
    std::memcpy(want, &h, 2);
    for (int j = 0; j < 32; ++j)
      want[2 + j] = static_cast<std::uint8_t>(
          static_cast<std::int8_t>(std::roundf(x[j] * id)));
    if (std::memcmp(want, got.data() + b * 34, 34) != 0 && bad++ < 3)
      std::fprintf(stderr, "q8 block %llu (amax %g) differs\n",
                   static_cast<unsigned long long>(b), amax);
  }
  CHECK(bad == 0);
}

// The threaded quantizer gives the serial one's bytes for any length
// (fewer blocks than threads included).
void TestQ8Parallel() {
  std::vector<std::uint16_t> src(32 * 5000);
  std::uint32_t state = 777;
  for (auto& v : src) {
    state = state * 1664525u + 1013904223u;
    v = static_cast<std::uint16_t>((state >> 16 & 0x80FFu) | 0x3C00u);
  }
  for (const std::uint64_t blocks : {0, 1, 3, 15, 16, 17, 4999, 5000}) {
    const std::uint64_t n = blocks * 32;
    std::vector<std::uint8_t> a(Q8_0Bytes(n) + 1, 0xAB), b = a;
    QuantizeBf16ToQ8_0(src.data(), n, a.data());
    QuantizeBf16ToQ8_0Parallel(src.data(), n, b.data());
    CHECK(a == b);
  }
}

/// The plan types of bound weights, as Engine::Impl::PlanOf reads them (a
/// copy: PlanOf is private to engine.cpp).
std::array<fs::LayerTypes, 24> TypesOf(const Inkling2Weights& w) {
  const auto ty = [](const TensorRef& r) {
    return r ? static_cast<int>(r.type) : fs::kPlanNone;
  };
  std::array<fs::LayerTypes, 24> t{};
  for (std::size_t il = 0; il < t.size(); ++il) {
    const LayerWeights& L = w.layers[il];
    t[il] = {.global = L.is_global,
             .q = ty(L.attn_q),
             .k = ty(L.attn_k),
             .v = ty(L.attn_v),
             .gate = ty(L.attn_gate),
             .rel = ty(L.attn_rel),
             .out = ty(L.attn_output),
             .sink = ty(L.attn_sink_proj),
             .kconv = ty(L.attn_k_conv_proj),
             .vconv = ty(L.attn_v_conv_proj),
             .gate_up = ty(L.ffn_gate_up_exps),
             .down = ty(L.ffn_down_exps)};
  }
  return t;
}

// --inkling-dense-precision q8_0 on our official MXFP8 conversion (BF16
// dense, sink and conv taps, NVFP4 experts 0-19, MXFP8 20-23, BF16 head and
// embedding): the six projections of every layer and the head become Q8_0
// (UD-Q4_K_XL's set), nothing else changes, and the plan takes the integer
// tier for them beside the experts' own kernels, batch capable. A file
// already Q8_0 is left alone.
void TestDenseQ8Retype() {
  static const char kFake[512] = {};  // distinct keys, never read
  const auto ref = [&](GgmlType type, std::uint64_t n0, std::uint64_t n1,
                       std::size_t offset) {
    TensorRef t;
    t.data = kFake + offset;
    t.type = type;
    t.ne = {n0, n1, 1};
    t.n_dims = 2;
    t.size_bytes = static_cast<std::size_t>(n0 * n1 * 2);
    return t;
  };
  const auto build = [&](GgmlType dense) {
    Inkling2Weights w;
    std::size_t off = 0;
    for (int il = 0; il < 24; ++il) {
      auto& L = w.layers[il];
      L.is_global = IsGlobal(il);
      L.attn_q = ref(dense, 2304, 3072, off++);
      L.attn_k = ref(dense, 2304, 1024, off++);
      L.attn_v = ref(dense, 2304, 1024, off++);
      L.attn_gate = ref(dense, 2304, 3072, off++);
      L.attn_rel = ref(dense, 2304, 384, off++);
      L.attn_output = ref(dense, 3072, 2304, off++);
      L.attn_sink_proj = ref(GgmlType::kBF16, 2304, 24, off++);
      if (L.is_global) {
        L.attn_k_conv_proj = ref(GgmlType::kBF16, 2304, 32, off++);
        L.attn_v_conv_proj = ref(GgmlType::kBF16, 2304, 32, off++);
      }
      const GgmlType ex = il < 20 ? kNvfp4 : kMxfp8E4m3;
      L.ffn_gate_up_exps = ref(ex, 2304, 2304, off++);
      L.ffn_down_exps = ref(ex, 1152, 2304, off++);
    }
    w.output = ref(dense, 2304, 200058, off++);
    w.token_embd = ref(GgmlType::kBF16, 2304, 200058, off++);
    return w;
  };
  {
    auto w = build(GgmlType::kBF16);
    CHECK(RetypeDenseToQ8_0(w) == 24 * 6 + 1);
    std::size_t names = 0;
    ForEachDenseMatrix(w, [&](const std::string& name, TensorRef& t) {
      ++names;
      CHECK(t.type == GgmlType::kQ8_0 && t.q8_from_bf16);
      CHECK(t.size_bytes == Q8_0Bytes(t.Elements()));
      CHECK(name == "output.weight" || name.rfind("blk.", 0) == 0);
    });
    CHECK(names == 24 * 6 + 1);
    CHECK(w.token_embd.type == GgmlType::kBF16 && !w.token_embd.q8_from_bf16);
    for (int il = 0; il < 24; ++il) {
      const auto& L = w.layers[il];
      CHECK(L.attn_sink_proj.type == GgmlType::kBF16);
      CHECK(!L.is_global || L.attn_k_conv_proj.type == GgmlType::kBF16);
      CHECK(!L.ffn_gate_up_exps.q8_from_bf16);
    }
    const auto p = Plan(TypesOf(w), static_cast<int>(w.output.type));
    CHECK(p.batch_capable);
    CHECK(p.head_fast && !p.head_bf16);
    for (int il = 0; il < 24; ++il) {
      const auto& f = p.layer[il];
      CHECK(f.proj && f.oproj && f.tiny);
      CHECK(!f.bproj && !f.btiny && !f.boproj);
      if (il < 20) {
        CHECK(f.moe == fs::kPlanMoeNvfp4 && !f.bmoe);
      } else {
        CHECK(f.moe == fs::kPlanMoeNone && f.bmoe && f.bmx);
      }
    }
    CHECK(RetypeDenseToQ8_0(w) == 0);  // already Q8_0
  }
  {
    auto w = build(GgmlType::kQ8_0);
    CHECK(RetypeDenseToQ8_0(w) == 0);
    CHECK(!w.output.q8_from_bf16 && !w.layers[3].attn_q.q8_from_bf16);
  }
}

// Upstream's UD-Q4_K_XL: Q8_0 dense and head, NVFP4 experts 0-19, Q8_0
// experts 20-23; the small projections F32 or BF16. The integer tier exactly
// as before, no BF16 flag.
void TestQ4Layout() {
  for (const int small : {fs::kPlanF32, fs::kPlanBF16, fs::kPlanF16}) {
    const auto p =
        Plan(Layout(fs::kPlanQ8_0, small, fs::kPlanNvfp4, fs::kPlanQ8_0),
             fs::kPlanQ8_0);
    CHECK(p.batch_capable);
    CHECK(p.head_fast && !p.head_bf16);
    for (int il = 0; il < 24; ++il) {
      const auto& f = p.layer[il];
      CHECK(f.proj && f.oproj && f.tiny);
      CHECK(!f.bproj && !f.btiny && !f.boproj && !f.bmoe);
      CHECK(f.moe == (il < 20 ? fs::kPlanMoeNvfp4 : fs::kPlanMoeQ8));
    }
  }
}

// The BF16 launch takes the small projections only when they are BF16
// themselves; F32 ones run Tiny beside it.
void TestBf16WithF32Small() {
  const auto p =
      Plan(Layout(fs::kPlanBF16, fs::kPlanF32, fs::kPlanNvfp4, fs::kPlanBF16),
           fs::kPlanBF16);
  CHECK(p.batch_capable);
  for (const auto& f : p.layer)
    CHECK(f.bproj && f.tiny && !f.btiny);
}

void TestNotBatchCapable() {
  const int bf = fs::kPlanBF16, q8 = fs::kPlanQ8_0;
  {  // one projection of one layer in another type: generic for that layer
    auto t = Layout(bf, bf, fs::kPlanNvfp4, bf);
    t[7].rel = q8;
    const auto p = Plan(t, bf);
    CHECK(!p.batch_capable);
    CHECK(!p.layer[7].proj && !p.layer[7].bproj);
    CHECK(p.layer[6].bproj && p.layer[8].bproj);
  }
  {  // experts of mixed types
    auto t = Layout(bf, bf, fs::kPlanNvfp4, bf);
    t[21].down = q8;
    const auto p = Plan(t, bf);
    CHECK(!p.batch_capable);
    CHECK(p.layer[21].moe == fs::kPlanMoeNone && !p.layer[21].bmoe);
  }
  {  // a head without a fast kernel (Q6_K)
    const auto p = Plan(Layout(bf, bf, fs::kPlanNvfp4, bf), 14);
    CHECK(!p.batch_capable && !p.head_fast && !p.head_bf16);
  }
  {  // a quantised sink projection: no Tiny path
    const auto p = Plan(Layout(bf, q8, fs::kPlanNvfp4, bf), bf);
    CHECK(!p.batch_capable);
    CHECK(!p.layer[0].tiny && !p.layer[0].btiny);
  }
  {  // Packed expert blocks and BF16 fragment pairs have different alignments.
    const auto plan = [&](int format, int hidden, int ff) {
      return fs::PlanDecode(Layout(q8, bf, format, format), q8, hidden, ff, 24);
    };
    CHECK(plan(fs::kPlanNvfp4, 2304, 1984).batch_capable);
    CHECK(!plan(fs::kPlanNvfp4, 2304, 2016).batch_capable);
    CHECK(plan(q8, 2304, 2016).batch_capable);
    CHECK(!plan(q8, 2304, 2000).batch_capable);
    CHECK(plan(fs::kPlanMxfp8, 2304, 2016).layer[0].bmx);
    CHECK(!plan(fs::kPlanMxfp8, 2304, 2000).layer[0].bmoe);
    CHECK(plan(bf, 100, 176).layer[0].bmoe);
    CHECK(!plan(bf, 102, 176).layer[0].bmoe);
    CHECK(!plan(bf, 100, 177).layer[0].bmoe);
    CHECK(!plan(bf, 100, 0).layer[0].bmoe);
    const auto different_hidden = plan(q8, 160, 96);
    CHECK(different_hidden.layer[0].moe == fs::kPlanMoeQ8);
    CHECK(!different_hidden.batch_capable);
  }
  {  // a short layer list
    const auto t = Layout(bf, bf, fs::kPlanNvfp4, bf);
    const auto p = fs::PlanDecode(std::span(t.data(), 23), bf, 2304, 1152, 24);
    CHECK(!p.batch_capable);
  }
}

/// Every row of every matrix is in exactly one tile, a tile never spans two
/// matrices, and the kernel's lookup finds the owner.
void CheckCoverage(const fs::Bf16Gemv& g, const fs::Bf16Plan& p) {
  std::vector<std::vector<int>> seen(g.n);
  for (int i = 0; i < g.n; ++i)
    seen[i].assign(g.m[i].rows, 0);
  CHECK(p.blocks * fs::kBf16Waves >= p.tiles);
  for (int t = 0; t < p.tiles; ++t) {
    const int m = fs::Bf16TileMatrix(p.tile, g.n, t);
    CHECK(m >= 0 && m < g.n && t >= p.tile[m] && t < p.tile[m + 1]);
    const int row = t - p.tile[m];
    CHECK(row < g.m[m].rows);
    ++seen[m][row];
  }
  for (int i = 0; i < g.n; ++i)
    for (const int c : seen[i])
      CHECK(c == 1);
}

void TestBf16Plan() {
  float* const y = reinterpret_cast<float*>(16);  // never dereferenced
  // the decode projection launch: q | gate | rel | k | v | sink | k / v taps
  fs::Bf16Gemv g{};
  g.k = 2304;
  g.ldx = 3 * 2304;
  g.nb = 1;
  for (const int rows : {3072, 3072, 384, 1024, 1024, 24, 32, 32})
    g.m[g.n++] = {.w = y, .rows = rows, .in = 0, .y = y, .ys = 8576};
  auto p = fs::PlanBf16(g);
  CHECK(p.ok);
  CHECK(p.tiles == 3072 + 3072 + 384 + 1024 + 1024 + 24 + 32 + 32);
  CHECK(p.tile[1] == 3072 && p.tile[5] == 8576 && p.tile[8] == p.tiles);
  CHECK(p.groups == 1);
  CheckCoverage(g, p);
  // several tokens: one row per wave
  {
    fs::Bf16Gemv g8 = g;
    g8.nb = 8;
    const auto p8 = fs::PlanBf16(g8);
    CHECK(p8.ok && p8.tiles == 3072 + 3072 + 384 + 1024 + 1024 + 24 + 32 + 32);
    CheckCoverage(g8, p8);
  }
  // Odd row counts put boundaries inside an eight-wave block.
  fs::Bf16Gemv o = g;
  o.n = 3;
  o.m[0].rows = 3;
  o.m[1].rows = 1;
  o.m[2].rows = 5;
  p = fs::PlanBf16(o);
  CHECK(p.ok && p.tiles == 3 + 1 + 5);
  CheckCoverage(o, p);
  // the LM head: 200,058 rows, one decode step, one token group
  fs::Bf16Gemv h{};
  h.k = 2304;
  h.ldx = 2304;
  h.nb = 1;
  h.softcap = 30.f;
  h.m[h.n++] = {.w = y, .rows = 200058, .in = 0, .y = y, .ys = 200058};
  p = fs::PlanBf16(h);
  CHECK(p.ok && p.tiles == 200058 && p.blocks == 25008 && p.groups == 1);
  CheckCoverage(h, p);
  // token groups: prefill passes and drafter injections
  for (const auto& [nb, groups] : std::vector<std::pair<int, int>>{
           {1, 1}, {4, 1}, {5, 2}, {257, 65}, {2048, 512}, {4096, 1024}}) {
    h.nb = nb;
    p = fs::PlanBf16(h);
    CHECK(p.ok && p.groups == groups);
  }
  // the drafter's down projection: one row per wave
  fs::Bf16Gemv d{};
  d.k = 9216;
  d.ldx = 9216;
  d.nb = 64;
  d.m[d.n++] = {.w = y, .rows = 2304, .in = 0, .y = y, .ys = 2304};
  p = fs::PlanBf16(d);
  CHECK(p.ok && p.tiles == 2304 && p.blocks == 288);
  CheckCoverage(d, p);
  // refused shapes
  fs::Bf16Gemv bad = h;
  bad.nb = 1;
  bad.k = 0;
  CHECK(!fs::PlanBf16(bad).ok);
  bad = h;
  bad.n = 0;
  CHECK(!fs::PlanBf16(bad).ok);
  bad = h;
  bad.n = 9;
  CHECK(!fs::PlanBf16(bad).ok);
  bad = h;
  bad.ldx = -1;
  CHECK(!fs::PlanBf16(bad).ok);
  bad = h;
  bad.m[0].rows = 0;
  CHECK(!fs::PlanBf16(bad).ok);
  bad = h;
  bad.nb = 0;
  CHECK(!fs::PlanBf16(bad).ok);
  bad = h;
  bad.nb = 2;
  bad.m[0].ys = 0;
  CHECK(!fs::PlanBf16(bad).ok);
  for (const int k : {1152, 2304, 3072, 9216})
    CHECK(fs::Bf16SupportedK(k));
  CHECK(fs::Bf16SupportedK(4608) && !fs::Bf16SupportedK(0));
}

constexpr DraftSpec kDraftFixture{3, 2304, 24, 8, 128, 9216, 8};

/// A drafter's tensor table: every layer matrix of type `type`, then the
/// overrides.
std::map<std::string, DraftTensorMeta> DraftFile(
    GgmlType type,
    const std::map<std::string, std::optional<DraftTensorMeta>>& edit = {}) {
  std::map<std::string, DraftTensorMeta> f;
  for (int l = 0; l < kDraftLayers; ++l)
    for (const auto& m : kDraftFixture.Matrices())
      f["blk." + std::to_string(l) + "." + std::string(m.suffix)] = {
          type, m.input_columns, m.output_rows};
  for (const auto& [name, meta] : edit) {
    if (meta)
      f[name] = *meta;
    else
      f.erase(name);
  }
  return f;
}
std::optional<DraftMatrixType> Classify(
    const std::map<std::string, DraftTensorMeta>& f, std::string* why) {
  return ClassifyDraftMatrices(
      kDraftFixture,
      [&](std::string_view n) -> std::optional<DraftTensorMeta> {
        const auto it = f.find(std::string(n));
        if (it == f.end())
          return std::nullopt;
        return it->second;
      },
      why);
}
bool Has(const std::string& text, const std::string& part) {
  const bool found = text.find(part) != std::string::npos;
  if (!found)
    std::fprintf(stderr, "  reason '%s' lacks '%s'\n", text.c_str(),
                 part.c_str());
  return found;
}

void TestDraftLayout() {
  std::string why;
  const auto read_spec = [&](std::uint32_t width) {
    using inkling2_test::U32Array;
    const auto image = inkling2_test::BuildGguf(
        {{"general.architecture", std::string("dflash")},
         {"dflash.block_count", 3U},
         {"dflash.embedding_length", width},
         {"dflash.attention.head_count", 24U},
         {"dflash.attention.head_count_kv", 8U},
         {"dflash.feed_forward_length", 9216U},
         {"dflash.block_size", 8U},
         {"dflash.attention.sliding_window", 1025U},
         {"dflash.target_layers", U32Array{{5, 23, 41, 48}}}},
        {});
    auto file = gufo::core::GgufReader::OpenMemory(
        image.data(), image.size(), &why, {.allow_unsized_tensors = true});
    if (!file)
      throw std::runtime_error(why);
    return ReadDraftSpec(*file, 30.0F);
  };
  CHECK(read_spec(2304).Matrices()[0].output_rows == 3072);
  CHECK(read_spec(2304).Matrices()[6].input_columns == 9216);
  try {
    (void)read_spec(2048);
    CHECK(false);
  } catch (const std::runtime_error& error) {
    CHECK(Has(error.what(), "dflash.embedding_length"));
  }

  CHECK(Classify(DraftFile(GgmlType::kQ8_0), &why) == DraftMatrixType::kQ8_0);
  CHECK(Classify(DraftFile(GgmlType::kBF16), &why) == DraftMatrixType::kBF16);
  // one BF16 matrix among Q8_0 ones (and the reverse) is refused
  why.clear();
  CHECK(!Classify(DraftFile(GgmlType::kQ8_0,
                            {{"blk.2.ffn_down.weight",
                              DraftTensorMeta{GgmlType::kBF16, 9216, 2304}}}),
                  &why));
  CHECK(Has(why, "blk.2.ffn_down.weight is BF16") && Has(why, "Q8_0"));
  why.clear();
  CHECK(!Classify(DraftFile(GgmlType::kBF16,
                            {{"blk.0.attn_k_ctx.weight",
                              DraftTensorMeta{GgmlType::kQ8_0, 2304, 1024}}}),
                  &why));
  CHECK(Has(why, "blk.0.attn_k_ctx.weight is Q8_0"));
  why.clear();
  CHECK(!Classify(DraftFile(GgmlType::kBF16,
                            {{"blk.0.attn_q.weight",
                              DraftTensorMeta{GgmlType::kBF16, 3072, 2304}}}),
                  &why));
  CHECK(Has(why, "unexpected tensor blk.0.attn_q.weight"));
  // other types, sizes, a missing matrix
  why.clear();
  CHECK(!Classify(DraftFile(GgmlType::kF16), &why));
  CHECK(Has(why, "expected Q8_0 or BF16"));
  why.clear();
  CHECK(!Classify(DraftFile(GgmlType::kBF16,
                            {{"blk.1.attn_q.weight",
                              DraftTensorMeta{GgmlType::kBF16, 2304, 2048}}}),
                  &why));
  CHECK(Has(why, "unexpected tensor blk.1.attn_q.weight"));
  why.clear();
  CHECK(!Classify(DraftFile(GgmlType::kBF16, {{"blk.1.ffn_up.weight", {}}}),
                  &why));
  CHECK(Has(why, "missing tensor blk.1.ffn_up.weight"));
  // the reader overload on a GGUF without layer matrices
  {
    const auto image = inkling2_test::BuildGguf(
        {{"general.architecture", std::string("dflash")}}, {});
    std::string err;
    const auto reader = gufo::core::GgufReader::OpenMemory(
        image.data(), image.size(), &err, {.allow_unsized_tensors = true});
    CHECK(reader != nullptr);
    if (reader) {
      why.clear();
      CHECK(!ClassifyDraftMatrices(kDraftFixture, *reader, &why));
      CHECK(Has(why, "missing tensor blk.0.attn_q.weight"));
    }
  }
  // the target tensors the drafter borrows
  CHECK(DraftTargetSupported(GgmlType::kQ8_0, GgmlType::kQ8_0, &why));
  CHECK(DraftTargetSupported(GgmlType::kBF16, GgmlType::kBF16, &why));
  CHECK(DraftTargetSupported(GgmlType::kBF16, GgmlType::kQ8_0, &why));
  CHECK(DraftTargetSupported(GgmlType::kQ8_0, GgmlType::kBF16, &why));
  why.clear();
  CHECK(!DraftTargetSupported(GgmlType::kQ6_K, GgmlType::kQ8_0, &why));
  CHECK(Has(why, "token embedding"));
  why.clear();
  CHECK(!DraftTargetSupported(GgmlType::kBF16, GgmlType::kF16, &why));
  CHECK(Has(why, "LM head"));
}

void TestDraftBinding() {
  const auto& shape = dsp::kProposalAttention;
  CHECK(shape.Splits(0, 0, 0) == 2);
  CHECK(shape.Splits(248, 0, 0) == 2);
  CHECK(shape.Splits(249, 0, 0) == 3);
  CHECK(shape.Splits(4200, 0, 0) == shape.partitions);
  CHECK(shape.Splits(4200, 0, 256) == 3);
  CHECK(shape.Splits(4200, 4000, 256) == 2);
  CHECK(shape.ScratchFloats() == std::size_t{8} * 24 * 32 * 130);
  using gufo::core::speculative::SelectDraftVocabulary;
  const std::array energy{0.1F, 4.F, 2.F, 4.F, 8.F, 4.F};
  CHECK((SelectDraftVocabulary(energy.size(), 3, energy) ==
         std::vector<int>{1, 3, 4}));
  CHECK((SelectDraftVocabulary(3, 3, {}) == std::vector<int>{0, 1, 2}));
}

}  // namespace

int main() {
  TestDraftBinding();
  static_assert(dsp::ProposalCapacity(0) == 0);
  static_assert(dsp::ProposalCapacity(3) == 3);
  static_assert(dsp::ProposalCapacity(dsp::kBlock - 1) == dsp::kBlock - 1);
  try {
    (void)dsp::ProposalCapacity(dsp::kBlock);
    return 1;
  } catch (const std::invalid_argument&) {
  }
  TestOfficialLayout();
  TestMxfp8Layout();
  TestMxfp8Decode();
  TestDraftQ8();
  TestQ8Parallel();
  TestDenseQ8Retype();
  TestQ4Layout();
  TestBf16WithF32Small();
  TestNotBatchCapable();
  TestBf16Plan();
  TestDraftLayout();
  if (g_failures == 0)
    std::puts("inkling2 plan test: OK");
  return g_failures == 0 ? 0 : 1;
}
