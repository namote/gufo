// Definition checks of the sparse attention oracle
// (sparse_attention_reference.hpp), the shared attention shape rules at the
// NemoChonk sparse-MQA geometry (16 query heads x 256, one KV head, per-token
// selection of 2048) and Qwen4's (block ratio 4), and the shared attention
// program's gate-less, rotary-free and norm-free layouts.
#include "tests/kernels/sparse_attention_reference.hpp"

#include <bit>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <iterator>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "src/families/decoder/attention.hpp"
#include "src/kernels/rocm/attention/kvarn_shape.hpp"
#include "src/kernels/rocm/attention/selected_shape.hpp"

namespace {
using namespace gufo::tests::sparse_attention;
namespace a = gufo::hip::attention;
namespace plan = gufo::core::plan;

void Require(bool ok, const std::string& what) {
  if (!ok)
    throw std::runtime_error(what);
}

std::vector<float> Random(std::size_t n, std::uint32_t seed, float lo = -1.F,
                          float hi = 1.F) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> dist(lo, hi);
  std::vector<float> out(n);
  for (auto& v : out)
    v = dist(rng);
  return out;
}

// --- oracle ---

void CheckTopK() {
  const std::vector<double> scores{3, 1, 4, 1, 5, 9, 2, 6};
  Require(TopK(scores, 8) == std::vector<std::uint32_t>{0, 1, 2, 3, 4, 5, 6, 7},
          "a row that fits the budget keeps every position");
  Require(TopK(scores, 3) == std::vector<std::uint32_t>{4, 5, 7},
          "top three, ascending");
  const std::vector<double> flat(10, 0.5);
  Require(TopK(flat, 4) == std::vector<std::uint32_t>{0, 1, 2, 3},
          "equal scores keep the lower positions");
  const std::vector<double> ties{1, 2, 2, 2, 0};
  Require(TopK(ties, 2) == std::vector<std::uint32_t>{1, 2},
          "a tie at the threshold keeps the lower position");
  const std::vector<double> negative{-3, -1, -2, -0.5};
  Require(TopK(negative, 2) == std::vector<std::uint32_t>{1, 3},
          "signed scores rank by value");
}

// The definition's weight scale 128^-0.5 * 4^-0.5 is one positive factor
// per query row: it cannot change the ranking, so the selection does not
// apply it.
void CheckWeightScale() {
  constexpr std::uint32_t heads = 4, dim = 128, context = 600, top_k = 64;
  const auto q = Random(heads * dim, 1), k = Random(context * dim, 2),
             w = Random(heads, 3, -2.F, 2.F);
  std::vector<float> scaled(w);
  const double factor = 1.0 / std::sqrt(128.0) / 2.0;
  std::vector<double> plain(context), weighted(context);
  for (auto& v : scaled)
    v = float(v * factor);
  for (std::uint32_t s = 0; s < context; ++s) {
    plain[s] = IndexScore(q.data(), w.data(), k.data() + s * dim, heads, dim);
    weighted[s] =
        IndexScore(q.data(), scaled.data(), k.data() + s * dim, heads, dim);
  }
  Require(
      SelectionAgrees(plain, TopK(plain, top_k), TopK(weighted, top_k), 1e-6),
      "the positive weight scale keeps the selection");
  bool negative = false;
  for (double s : plain)
    negative |= s < 0;
  Require(negative, "negative head weights give negative scores");
}

void CheckAttention() {
  constexpr Heads g{16, 1, 256, 1.0 / 16.0};
  constexpr std::uint32_t context = 9;
  const auto q = Random(g.heads * g.dim, 4), k = Random(context * g.dim, 5),
             v = Random(context * g.dim, 6);
  std::vector<float> out(g.heads * g.dim);
  const std::vector<std::uint32_t> one{3};
  Attend(g, q.data(), k.data(), v.data(), one, out.data());
  for (std::uint32_t h = 0; h < g.heads; ++h)
    for (std::uint32_t i = 0; i < g.dim; ++i)
      Require(out[h * g.dim + i] == v[3 * g.dim + i],
              "one visible key returns its value for every head");
  // Selection of every causal position is dense causal attention.
  const auto dense =
      Positions(TopK(std::vector<double>(context, 0.0), 2048), context - 1, 1);
  Require(dense.size() == context, "ratio 1 has no incomplete tail");
  // Ratio 4 at position 9: blocks 0 and 1 complete, tail 8..9.
  Require(Positions(std::vector<std::uint32_t>{1}, 9, 4) ==
              std::vector<std::uint32_t>{4, 5, 6, 7, 8, 9},
          "block positions and the incomplete tail");
  // Two KV heads: heads 0..7 read KV head 0, 8..15 KV head 1.
  constexpr Heads gqa{16, 2, 4, 0.5};
  const auto k2 = Random(2 * 2 * 4, 7), v2 = Random(2 * 2 * 4, 8),
             q2 = Random(16 * 4, 9);
  std::vector<float> o2(16 * 4);
  Attend(gqa, q2.data(), k2.data(), v2.data(), std::vector<std::uint32_t>{1},
         o2.data());
  Require(o2[0] == v2[8] && o2[8 * 4] == v2[12], "GQA KV head of each group");
}

void CheckLayerNorm() {
  const std::vector<float> x{1, 2, 3, 6}, w{1, 1, 2, 1}, b{0, 0, 0, 1};
  const auto y = LayerNorm(x, w, b, 0.0);
  // mean 3, variance 3.5.
  const double s = 1.0 / std::sqrt(3.5);
  Require(std::abs(y[0] + 2 * s) < 1e-6 && std::abs(y[2]) < 1e-6 &&
              std::abs(y[3] - (3 * s + 1)) < 1e-6,
          "LayerNorm centres, scales and adds its bias");
}

// --- shape rules ---

void CheckShapes() {
  // NemoChonk sparse MQA: 16 query heads of 256, one KV head.
  Require(a::WmmaPrefillKernel(16, 1, 256) == a::WmmaPrefill::kGroup8,
          "MQA group 16 fills the 8-head WMMA tile");
  Require(a::WmmaPrefillContextLimit(16, 1, 256, 1) ==
              a::kWmmaMaskTokens / a::kWmmaMaskRatio,
          "the masked WMMA tile reads token selection over 65,536 tokens");
  Require(a::WmmaPrefillContextLimit(16, 1, 256, 2) == 0,
          "the masked WMMA tile reads four-token blocks or single tokens");
  Require(a::TiledPerQueryShape(16, 1, 256),
          "MQA 16 x 256 takes the tiled per-query kernel");
  Require(a::GatheredAttentionShape(16, 1, 256, 1, 2),
          "token selection gathers per-query rows");
  Require(!gufo::hip::KvarnSupportsGeometry(16, 1, 256),
          "KVarN refuses the MQA geometry (six query heads per KV head)");
  // Qwen4 shapes keep their routes.
  Require(a::WmmaPrefillKernel(16, 2, 256) == a::WmmaPrefill::kGroup8 &&
              a::WmmaPrefillKernel(24, 2, 256) == a::WmmaPrefill::kGroup12 &&
              a::WmmaPrefillKernel(32, 2, 256) == a::WmmaPrefill::kGroup8,
          "Qwen4 WMMA groups");
  Require(a::WmmaPrefillContextLimit(16, 2, 256, 4) == a::kWmmaMaskTokens,
          "Qwen4 masked WMMA extent");
  Require(a::WmmaPrefillKernel(16, 1, 128) == a::WmmaPrefill::kNone &&
              a::WmmaPrefillKernel(6, 1, 256) == a::WmmaPrefill::kNone,
          "other head widths and groups have no WMMA tile");
  Require(a::IndexerKeyRatio(1) && a::IndexerKeyRatio(4) &&
              a::IndexerKeyRatio(256) && !a::IndexerKeyRatio(0) &&
              !a::IndexerKeyRatio(3) && !a::IndexerKeyRatio(512),
          "key ratios divide a KV block");
  Require(!a::SparseSelection(1, 2048) && !a::SparseSelection(2048, 2048) &&
              a::SparseSelection(2049, 2048),
          "a pass whose rows see at most top_k positions skips the indexer");
}

void CheckScoreKeys() {
  std::vector<float> values{
      -INFINITY, -1e30F,
      -2.F,      -1.F,
      -1e-30F,   -std::numeric_limits<float>::denorm_min(),
      0.F,       std::numeric_limits<float>::denorm_min(),
      1e-30F,    1.F,
      2.F,       1e30F,
      INFINITY};
  const auto key = [](float f) {
    return a::OrderedScoreKey(std::bit_cast<std::uint32_t>(f));
  };
  for (std::size_t i = 0; i + 1 < values.size(); ++i)
    Require(key(values[i]) < key(values[i + 1]),
            "score keys keep float order at " + std::to_string(i));
  Require(key(-0.F) == key(0.F), "-0 ranks with +0");
  std::mt19937 rng(10);
  std::uniform_real_distribution<float> dist(-100.F, 100.F);
  for (int i = 0; i < 10000; ++i) {
    const float x = dist(rng), y = dist(rng);
    Require((x < y) == (key(x) < key(y)), "random score keys keep order");
  }
}

// --- attention program ---

struct Layout {
  bool staged{}, kvarn{}, sparse{}, last{}, ready{}, output{true}, side{},
      qkv_fused{}, grouped{}, stacked{}, terms{}, queries{}, prepared{},
      packed_gate{}, wmma{}, q8{}, rotated{}, gathered{}, gated{}, qk_norm{},
      rotary{}, prefetch{true};
  unsigned q8_inputs{};
};
struct Widths {
  std::uint32_t hidden{3072}, query{4096}, kv{256}, packed{4096};
};
// A per-token indexer: weighted queries of LayerNorm(x), LayerNorm keys.
struct TokenSelection {
  bool sparse;
  const plan::Buffer keys{"index keys", 0, plan::Format::kF16}, iq{"iq"},
      iw{"weights"}, ik{"ik"}, mask{"selection mask", 0, plan::Format::kI32};
  void Inputs(plan::LaunchList& graph) const { graph.inputs.push_back(keys); }
  unsigned Width(plan::Buffer, const Widths& w) const { return w.hidden; }
  template<class Emit>
  void EmitIndex(Emit op, plan::Buffer x) const {
    if (!sparse)
      return;
    op("index_key", {x}, {ik});
    op("store_index", {ik, keys}, {keys});
    op("index_query", {x}, {iq});
    op("index_weights", {x}, {iw});
    op("select", {iq, iw, keys}, {mask});
  }
};

constexpr std::string_view kKernels[]{
    "project_q",   "project_k",     "project_v",     "unpack",
    "norm_q",      "norm_k",        "rope_q",        "rope_k",
    "store_k",     "store_v",       "per_query",     "wmma_dense",
    "wmma_sparse", "gate",          "output",        "index_key",
    "store_index", "index_query",   "index_weights", "select",
    "prefetch",    "rotate_output", "rotating_gate", "prepare_qkv",
    "stacked_qkv"};
template<std::size_t I>
bool Record(void* trace, const plan::BoundLaunch&) {
  static_cast<std::vector<std::string_view>*>(trace)->push_back(kKernels[I]);
  return true;
}
plan::KernelTable Kernels() {
  return []<std::size_t... I>(std::index_sequence<I...>) {
    return plan::KernelTable{{kKernels[I], Record<I>}...};
  }(std::make_index_sequence<std::size(kKernels)>{});
}
std::vector<std::string_view> Trace(const Layout& l) {
  const auto launches = gufo::families::decoder::AttentionLaunches(
      l, Kernels(), Widths{}, "per_query", TokenSelection{l.sparse});
  std::vector<std::string_view> trace;
  Require(plan::ExecutePlan(launches, &trace), "execute attention program");
  return trace;
}
using Names = std::vector<std::string_view>;

void CheckProgram() {
  // NemoChonk: no gate, no rotary, no Q/K norm.
  Require(Trace({.wmma = true}) == Names{"project_q", "project_k", "project_v",
                                         "prefetch", "store_k", "store_v",
                                         "wmma_dense", "wmma_dense", "output"},
          "dense ungated NoPE prefill projects Q directly");
  Require(Trace({.sparse = true}) ==
              Names{"project_q", "project_k", "project_v", "store_k", "store_v",
                    "index_key", "store_index", "index_query", "index_weights",
                    "select", "per_query", "output"},
          "sparse ungated NoPE decode");
  Require(Trace({.stacked = true, .rotary = true}) ==
              Names{"stacked_qkv", "unpack", "prefetch", "rope_q", "rope_k",
                    "store_k", "store_v", "per_query", "output"},
          "stacked ungated rows unpack q, k and v");
  Require(Trace({.prepared = true, .qk_norm = true}) ==
              Names{"project_q", "project_k", "project_v", "prepare_qkv",
                    "prefetch", "per_query", "output"},
          "ungated, unrotated prepared rows");
  // Qwen-style gated, normalized, rotary attention keeps every step.
  Require(Trace({.gated = true, .qk_norm = true, .rotary = true}) ==
              Names{"project_q", "project_k", "project_v", "unpack", "prefetch",
                    "norm_q", "norm_k", "rope_q", "rope_k", "store_k",
                    "store_v", "per_query", "gate", "output"},
          "gated attention");
  Require(Trace({.wmma = true, .gated = true, .qk_norm = true, .rotary = true})
                  .back() == "output",
          "WMMA gates in its epilogue");
  Require(
      Trace({.rotated = true}) == Names{"project_q", "project_k", "project_v",
                                        "prefetch", "store_k", "store_v",
                                        "per_query", "rotate_output", "output"},
      "ungated output conversion");
  const auto refused = [](const Layout& l) {
    try {
      Trace(l);
    } catch (const std::invalid_argument&) {
      return true;
    }
    return false;
  };
  Require(refused({.queries = true, .qk_norm = true}),
          "prepared query rows need a gate");
  Require(refused({.prepared = true}),
          "the fused preparation normalizes Q/K: refused without norms");
  Require(refused({.qkv_fused = true, .qk_norm = true}),
          "the fused projection rotates: refused without rotary");
}

}  // namespace

int main() {
  try {
    CheckTopK();
    CheckWeightScale();
    CheckAttention();
    CheckLayerNorm();
    CheckShapes();
    CheckScoreKeys();
    CheckProgram();
  } catch (const std::exception& e) {
    std::cerr << "FAIL: " << e.what() << '\n';
    return 1;
  }
  std::cout << "sparse attention reference: ok\n";
  return 0;
}
