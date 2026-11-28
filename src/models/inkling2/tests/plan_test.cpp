// Decode-path plan (hip/fast_plan.hpp), BF16 launch plan (hip/fast_bf16.hpp)
// and DSpark layout checks (dspark_layout.hpp). Host only: no GPU, no model
// files (I7A-DESIGN.md section 6).

#include <array>
#include <cstdio>
#include <gufo/ext/gguf_reader.hpp>
#include <map>
#include <optional>
#include <string>
#include <vector>

#include "src/models/inkling2/dspark_layout.hpp"
#include "src/models/inkling2/hip/fast_bf16.hpp"
#include "src/models/inkling2/hip/fast_plan.hpp"
#include "src/models/inkling2/tests/gguf_builder.hpp"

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
  return fs::PlanDecode(t, head, 2304, 1152);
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
  {  // other widths: no fast experts
    const auto p =
        fs::PlanDecode(Layout(bf, bf, fs::kPlanNvfp4, bf), bf, 2304, 2048);
    CHECK(!p.batch_capable);
    CHECK(p.layer[0].moe == fs::kPlanMoeNone && !p.layer[0].bmoe);
  }
  {  // a short layer list
    const auto t = Layout(bf, bf, fs::kPlanNvfp4, bf);
    const auto p = fs::PlanDecode(std::span(t.data(), 23), bf, 2304, 1152);
    CHECK(!p.batch_capable);
  }
}

/// Every row of every matrix is in exactly one tile, a tile never spans two
/// matrices, and the kernel's lookup finds the owner.
void CheckCoverage(const fs::Bf16Gemv& g, const fs::Bf16Plan& p) {
  const int r = fs::Bf16RowsPerWave(g.k);
  std::vector<std::vector<int>> seen(g.n);
  for (int i = 0; i < g.n; ++i)
    seen[i].assign(g.m[i].rows, 0);
  CHECK(p.blocks * fs::kBf16Waves >= p.tiles);
  for (int t = 0; t < p.tiles; ++t) {
    const int m = fs::Bf16TileMatrix(p.tile, g.n, t);
    CHECK(m >= 0 && m < g.n && t >= p.tile[m] && t < p.tile[m + 1]);
    const int r0 = (t - p.tile[m]) * r;
    for (int i = 0; i < r; ++i)
      if (r0 + i < g.m[m].rows)
        ++seen[m][r0 + i];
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
  g.nb = 8;
  for (const int rows : {3072, 3072, 384, 1024, 1024, 24, 32, 32})
    g.m[g.n++] = {.w = y, .rows = rows, .in = 0, .y = y, .ys = 8576};
  auto p = fs::PlanBf16(g);
  CHECK(p.ok);
  CHECK(p.tiles == (3072 + 3072 + 384 + 1024 + 1024 + 24 + 32 + 32) / 2);
  CHECK(p.tile[1] == 1536 && p.tile[5] == 4288 && p.tile[8] == p.tiles);
  CHECK(p.groups == 1);
  CheckCoverage(g, p);
  // odd row counts: the last tile of a matrix is half used
  fs::Bf16Gemv o = g;
  o.n = 3;
  o.m[0].rows = 3;
  o.m[1].rows = 1;
  o.m[2].rows = 5;
  p = fs::PlanBf16(o);
  CHECK(p.ok && p.tiles == 2 + 1 + 3);
  CheckCoverage(o, p);
  // the LM head: 200,058 rows, verification width 64, one token group
  fs::Bf16Gemv h{};
  h.k = 2304;
  h.ldx = 2304;
  h.nb = 64;
  h.softcap = 30.f;
  h.m[h.n++] = {.w = y, .rows = 200058, .in = 0, .y = y, .ys = 200058};
  p = fs::PlanBf16(h);
  CHECK(p.ok && p.tiles == 100029 && p.blocks == 12504 && p.groups == 1);
  CheckCoverage(h, p);
  // token groups: prefill passes and drafter injections
  for (const auto& [nb, groups] : std::vector<std::pair<int, int>>{
           {1, 1}, {256, 1}, {257, 2}, {2048, 8}, {4096, 16}}) {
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
  CHECK(fs::Bf16RowsPerWave(9216) == 1 && fs::Bf16RowsPerWave(3072) == 1 &&
        fs::Bf16RowsPerWave(2304) == 2 && fs::Bf16RowsPerWave(1152) == 2);
  CHECK(p.ok && p.tiles == 2304 && p.blocks == 288);
  CheckCoverage(d, p);
  // refused shapes
  fs::Bf16Gemv bad = h;
  bad.nb = 1;
  bad.k = 2048;
  CHECK(!fs::PlanBf16(bad).ok);
  bad = h;
  bad.n = 0;
  CHECK(!fs::PlanBf16(bad).ok);
  bad = h;
  bad.n = 9;
  CHECK(!fs::PlanBf16(bad).ok);
  bad = h;
  bad.ldx = 2306;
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
  CHECK(!fs::Bf16SupportedK(4608) && !fs::Bf16SupportedK(0));
}

/// A drafter's tensor table: every layer matrix of type `type`, then the
/// overrides.
std::map<std::string, DraftTensorMeta> DraftFile(
    GgmlType type,
    const std::map<std::string, std::optional<DraftTensorMeta>>& edit = {}) {
  std::map<std::string, DraftTensorMeta> f;
  for (int l = 0; l < kDraftLayers; ++l)
    for (const auto& m : kDraftMatrices)
      f["blk." + std::to_string(l) + "." + std::string(m.suffix)] = {
          type, m.elements};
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
  CHECK(Classify(DraftFile(GgmlType::kQ8_0), &why) == DraftMatrixType::kQ8_0);
  CHECK(Classify(DraftFile(GgmlType::kBF16), &why) == DraftMatrixType::kBF16);
  // one BF16 matrix among Q8_0 ones (and the reverse) is refused
  why.clear();
  CHECK(
      !Classify(DraftFile(GgmlType::kQ8_0,
                          {{"blk.2.ffn_down.weight",
                            DraftTensorMeta{GgmlType::kBF16, 9216ull * 2304}}}),
                &why));
  CHECK(Has(why, "blk.2.ffn_down.weight is BF16") && Has(why, "Q8_0"));
  why.clear();
  CHECK(
      !Classify(DraftFile(GgmlType::kBF16,
                          {{"blk.0.attn_k_ctx.weight",
                            DraftTensorMeta{GgmlType::kQ8_0, 2304ull * 1024}}}),
                &why));
  CHECK(Has(why, "blk.0.attn_k_ctx.weight is Q8_0"));
  // other types, sizes, a missing matrix
  why.clear();
  CHECK(!Classify(DraftFile(GgmlType::kF16), &why));
  CHECK(Has(why, "expected Q8_0 or BF16"));
  why.clear();
  CHECK(
      !Classify(DraftFile(GgmlType::kBF16,
                          {{"blk.1.attn_q.weight",
                            DraftTensorMeta{GgmlType::kBF16, 2304ull * 2048}}}),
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
      CHECK(!ClassifyDraftMatrices(*reader, &why));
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

}  // namespace

int main() {
  TestOfficialLayout();
  TestQ4Layout();
  TestBf16WithF32Small();
  TestNotBatchCapable();
  TestBf16Plan();
  TestDraftLayout();
  if (g_failures == 0)
    std::puts("inkling2 plan test: OK");
  return g_failures == 0 ? 0 : 1;
}
