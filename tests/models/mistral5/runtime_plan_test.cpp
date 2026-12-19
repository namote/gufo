// The Mistral 5 pass programs build (every slot written before it is read,
// formats agree) for every pass class, take the routes the shape rules
// select, and name only kernels of their declared sets. The MTP passes and
// the verification pass class follow DEFINITION h and the rollback rule.

#include <algorithm>
#include <array>
#include <iostream>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>

#include "src/models/mistral5/runtime/plan.hpp"
#include "tests/models/mistral5/fixture.hpp"

namespace m5 = gufo::models::mistral5;
namespace rt = gufo::models::mistral5::runtime;
using gufo::core::plan::BoundLaunch;
using gufo::core::plan::KernelTable;

namespace {

void Require(bool ok, const std::string& what) {
  if (!ok)
    throw std::runtime_error(what);
}

// Bound programs keep kernel pointers, not names: each name binds its own
// pointer so the checks can read the route back.
template<std::size_t I>
bool Marker(void*, const BoundLaunch&) {
  return true;
}
template<std::size_t... I>
constexpr std::array<gufo::core::plan::Kernel, sizeof...(I)> Markers(
    std::index_sequence<I...>) {
  return {&Marker<I>...};
}
constexpr auto kMarkers = Markers(std::make_index_sequence<64>());
std::map<gufo::core::plan::Kernel, std::string> marked;

KernelTable Table(std::span<const std::string_view> names) {
  Require(names.size() <= kMarkers.size(), "more kernel names than markers");
  KernelTable table;
  marked.clear();
  for (std::size_t i = 0; i < names.size(); ++i) {
    table.emplace(names[i], kMarkers[i]);
    marked[kMarkers[i]] = std::string(names[i]);
  }
  return table;
}

std::vector<std::string> Names(const rt::Program& program) {
  std::vector<std::string> out;
  for (const auto& op : program)
    out.push_back(marked.at(op.kernel));
  return out;
}

bool Has(const std::vector<std::string>& names, std::string_view n) {
  return std::ranges::find(names, n) != names.end();
}

void TrunkOrder(const m5::Config& c, bool beside);

void Trunk(const m5::Config& c) {
  for (bool beside : {false, true})
    TrunkOrder(c, beside);
  for (bool shortcut : {false, true}) {
    gufo::core::plan::BuildPlan(rt::MixerVisitList(shortcut),
                                Table(rt::VisitKernels()));
    // An expert block's write adds the returned shared rows.
    const auto feed = Names(gufo::core::plan::BuildPlan(
        rt::FeedVisitList(shortcut), Table(rt::VisitKernels()),
        rt::VisitRules()));
    Require(
        feed == (shortcut ? std::vector<std::string>{"read", "ffn", "write_sum"}
                          : std::vector<std::string>{"read", "ffn", "write"}),
        "the shared add folds into the feed-forward write");
  }
  // Unfused, the visit adds before the write.
  Require(Names(gufo::core::plan::BuildPlan(rt::FeedVisitList(true),
                                            Table(rt::VisitKernels()))) ==
              std::vector<std::string>{"read", "ffn", "add", "write"},
          "unfused feed-forward visit");
  // The MTP block adds the shared rows inside its MoE program.
  for (bool prefill : {false, true}) {
    const auto whole =
        Names(rt::MoeProgram({prefill, false}, Table(rt::MoeKernels()), false));
    const auto trunk =
        Names(rt::MoeProgram({prefill, false}, Table(rt::MoeKernels()), true));
    Require(whole.back() == "shared_add" && trunk.back() == "latent_up" &&
                whole.size() == trunk.size() + 1,
            "the trunk's MoE program returns the shared rows");
  }
  // The routed part reads only the shortcut and carries the latent up
  // projection; the shared expert stays with the feed-forward visit, whose
  // write adds its rows after the join.
  const auto moe =
      rt::MoeProgram({false, false}, Table(rt::MoeKernels()), true);
  const auto split = rt::SplitRouted(moe);
  const auto early = Names(split.routed), shared = Names(split.shared),
             finish = Names(split.finish);
  Require(Has(early, "router") && Has(early, "ungated_down") &&
              Has(early, "latent_norm") && early.back() == "latent_up" &&
              !Has(early, "shared_up_q8") && Has(shared, "shared_up_q8") &&
              Has(shared, "shared_down_q8") && finish.empty() &&
              early.size() + shared.size() == moe.size(),
          "the routed MoE part runs from the shortcut alone through the "
          "latent up projection, the shared expert before the join");
  // A whole program (the shared add inside) keeps a finish after the join.
  const auto whole = rt::SplitRouted(
      rt::MoeProgram({false, false}, Table(rt::MoeKernels()), false));
  Require(Names(whole.finish) == std::vector<std::string>{"shared_add"},
          "a whole MoE program adds the shared rows after the join");
  gufo::core::plan::BuildPlan(rt::MixerRestList(), Table(rt::VisitKernels()));
  gufo::core::plan::BuildPlan(rt::FeedSharedList(), Table(rt::VisitKernels()));
  Require(Names(gufo::core::plan::BuildPlan(
              rt::FeedFinishList(), Table(rt::VisitKernels()),
              rt::VisitRules())) == std::vector<std::string>{"write_sum"},
          "the feed finish writes the result with the shared rows");
  for (bool prefill : {false, true})
    Require(gufo::families::decoder::SelectMoe(
                rt::MoeFeaturesOf(), rt::MoeKey({prefill, false}, true))
                .return_shared,
            "the trunk MoE program returns the shared rows");
}

void TrunkOrder(const m5::Config& c, bool beside) {
  auto forward = rt::ForwardList(c, beside);
  // BuildPlan validates the side lane: forked after the shortcut read,
  // joined before the feed-forward visit, no conflicting slots.
  const auto program = gufo::core::plan::BuildPlan(std::move(forward),
                                                   Table(rt::ForwardKernels()));
  const auto names = Names(program);
  const auto experts = std::ranges::count_if(c.blocks, [](const auto& b) {
    return b.kind.feed == gufo::families::decoder::FeedForward::Experts;
  });
  Require(std::ranges::count(names, "routed") == (beside ? experts : 0) &&
              std::ranges::count(names, "shortcut") == (beside ? experts : 0),
          "expert blocks run their routed part beside the mixer");
  Require(names.front() == "embed" && names.back() == "head",
          "the pass embeds first and ends in the head");
  Require((names.at(1) == "insert images") == c.vision.has_value(),
          "vision patches are inserted before residual reads");
  std::size_t feeds = 0, mixers = 0;
  for (const auto& n : names) {
    feeds += n == "feed forward";
    mixers += n == "recurrent" || n == "attention";
  }
  const auto with_feed = std::ranges::count_if(c.blocks, [](const auto& b) {
    return b.kind.feed != gufo::families::decoder::FeedForward::None;
  });
  Require(
      mixers == c.blocks.size() && feeds == static_cast<std::size_t>(with_feed),
      "one mixer visit per block, a feed-forward visit per FFN block");
}

void Attention(const m5::Config& c) {
  for (bool prefill : {false, true})
    for (bool sparse : {false, true}) {
      const rt::PassClass pass{prefill, sparse};
      // A context within the masked WMMA tile's extent, and one past it.
      const auto names = Names(
          rt::AttentionProgram(c, pass, 16384, Table(rt::AttentionKernels())));
      const auto wide = Names(rt::AttentionProgram(
          c, pass, 1U << 20, Table(rt::AttentionKernels())));
      const auto tag = std::string(prefill ? "prefill" : "decode") +
                       (sparse ? " sparse" : " dense");
      const auto packed = Names(rt::AttentionProgram(
          c, pass, 16384, Table(rt::AttentionKernels()), true));
      for (const auto key :
           {"rotate_kv", "quant_boundary", "rotate_q", "rotate_context"})
        Require(!Has(names, key) && Has(packed, key),
                tag + ": symmetric cache basis");
      Require(Has(packed, "wmma_sparse") == (prefill && sparse) &&
                  Has(packed, rt::kPerQuery) == !prefill,
              tag + ": packed geometry uses the shared tile rules");
      Require(Has(names, "index_key") && Has(names, "store_index"),
              tag + ": every pass stores the indexer keys");
      Require(Has(names, "select") == sparse,
              tag + ": only a sparse pass selects");
      Require(Has(names, "wmma_dense") == prefill &&
                  Has(names, "wmma_sparse") == (prefill && sparse),
              tag + ": the WMMA tile serves prompt chunks");
      Require(Has(names, rt::kPerQuery) == !prefill,
              tag + ": the per-query kernel serves decode rows");
      Require(Has(wide, "wmma_sparse") == false &&
                  Has(wide, rt::kPerQuery) == (!prefill || sparse),
              tag + ": past the mask extent sparse chunks attend per query");
      Require(
          !Has(names, "rope_q") && !Has(names, "norm_q") && !Has(names, "gate"),
          tag + ": NoPE, no Q/K norm, no gate");
      Require(names.back() == "output", tag + ": ends in the output");
      Require(Has(names, "quantize") == !prefill &&
                  Has(names, "project_q8_q") == !prefill &&
                  Has(names, "project_q8_v") == !prefill &&
                  Has(names, "project_q") == prefill,
              tag + ": row passes project Q, K and V from one packed copy");
    }
}

void Gdp(const m5::Config& c) {
  const auto g = rt::GdpGeometry(c);
  const auto& d = c.gdp;
  Require(g.channels == 16896 && g.alpha_rows == 96 &&
              g.value == d.heads * d.v_head_dim,
          "GDP geometry: q|k|v channels, gate rows, decay|beta rows");
  for (bool prefill : {false, true}) {
    const auto names =
        Names(rt::GdpProgram(c, {prefill, false}, Table(rt::GdpKernels())));
    const std::vector<std::string> want =
        prefill ? std::vector<std::string>{"qkv", "gate", "alpha", "recurrence",
                                           "out"}
                : std::vector<std::string>{"quantize", "qkv_q8", "gate_q8",
                                           "recurrence_alpha", "out_q8"};
    Require(names == want,
            "GDP program: prompt passes separate F32 projections; decode "
            "quantizes once, fuses decay/beta and packs the output rows; no "
            "prefetch");
  }
  // Several sessions' rows: one batched recurrence over their states, chosen
  // by the pass key, with the separate decay/beta and the float output.
  const auto batched =
      Names(rt::GdpProgram(c, {false, false, true}, Table(rt::GdpKernels())));
  Require(batched == std::vector<std::string>{"quantize", "qkv_q8", "gate_q8",
                                              "alpha", "recurrence", "out"},
          "GDP program: a batched pass keeps decay/beta and the output "
          "projection apart");
}

void Moe() {
  for (bool prefill : {false, true}) {
    const auto names =
        Names(rt::MoeProgram({prefill, false}, Table(rt::MoeKernels()), true));
    Require(Has(names, "latent_down") && Has(names, "latent_up") &&
                Has(names, "latent_norm"),
            "latent MoE runs the latent projections");
    Require(Has(names, "wmma_gate") == prefill &&
                Has(names, "ungated_up") == !prefill,
            "prompt chunks take the F16 expert tiles, decode the GEMV");
    Require(!Has(names, "gated_vec"), "experts are ungated");
  }
}

void Dense() {
  for (bool prefill : {false, true})
    Require(Names(rt::DenseFfnProgram({prefill, false},
                                      Table(rt::DenseFfnKernels()))) ==
                (prefill ? std::vector<std::string>{"up", "down"}
                         : std::vector<std::string>{"up_q8", "down_q8"}),
            "dense FFN: row passes pack the down rows in the activation");
  for (bool prefill : {false, true}) {
    const auto key = rt::DenseKey({prefill, false});
    const auto recipe =
        gufo::families::decoder::SelectDense(rt::kQ8Projection, key);
    const auto program = gufo::families::decoder::BuildDensePlan(
        recipe, Table(rt::ProjectionKernels()));
    const auto n = Names(program);
    Require(Has(n, prefill ? "tiled_gemm" : "vec"),
            "Q8_0 projections: tiled GEMM for chunks, packed GEMV for rows");
  }
  const auto half = Names(gufo::families::decoder::BuildDensePlan(
      gufo::families::decoder::SelectDense(rt::kQ8HalfProjection,
                                           rt::DenseKey({true, false})),
      Table(rt::ProjectionKernels())));
  Require(half == std::vector<std::string>{"half", "half_gemm"},
          "wide Q8_0 prompt projections: F16 rows, Q8_0 x F16 tiles");
}

void Mtp(const m5::Config& c) {
  Require(c.mtp.has_value(), "the fixture has an MTP module");
  const auto full = Names(
      gufo::core::plan::BuildPlan(rt::MtpList(true), Table(rt::MtpKernels())));
  const std::vector<std::string> want{
      "embed",     "joined",   "project",  "attention_norm",
      "attention", "residual", "ffn_norm", "shortcut_norm",
      "ffn",       "combine",  "head"};
  Require(full == want,
          "MTP pass: [e; hh] projection, attention residual, routed experts "
          "on the shortcut of x, shared expert on res, norm, head");
  const auto cache = Names(
      gufo::core::plan::BuildPlan(rt::MtpList(false), Table(rt::MtpKernels())));
  const auto visual = Names(gufo::core::plan::BuildPlan(
      rt::MtpList(false, true), Table(rt::MtpKernels())));
  Require(visual.at(1) == "insert images" && visual.at(2) == "joined" &&
              !Has(Names(gufo::core::plan::BuildPlan(rt::MtpList(true, true),
                                                     Table(rt::MtpKernels()))),
                   "insert images"),
          "only the prompt MTP cache joins visual features");
  const std::vector<std::string> want_cache{"embed", "joined", "project",
                                            "attention_norm", "cache"};
  Require(cache == want_cache,
          "MTP cache rows: no attention output, experts or head");
  const auto rows =
      Names(rt::AttentionCacheProgram(Table(rt::AttentionKernels())));
  const std::vector<std::string> want_rows{"project_k", "project_v",
                                           "store_k",   "store_v",
                                           "index_key", "store_index"};
  Require(rows == want_rows,
          "attention cache rows: K/V and the indexer keys only");
  // Verification rows take the row routes (recorded recurrent updates);
  // prompt chunks the matrix routes; sparse past the indexer's keep.
  const auto top_k = c.attention.indexer.top_k;
  Require(!rt::PassClassOf(8, 100, top_k, true).prefill &&
              rt::PassClassOf(8, 100, top_k, false).prefill &&
              !rt::PassClassOf(1, 100, top_k, false).prefill,
          "verification and decode rows take the row routes");
  Require(!rt::PassClassOf(1, top_k, top_k, false).sparse &&
              rt::PassClassOf(1, top_k + 1, top_k, false).sparse,
          "sparse once the last query sees more than top-k positions");
}

}  // namespace

int main() {
  try {
    const auto c = m5::Config::Parse(Fixture());
    Trunk(c);
    Attention(c);
    Gdp(c);
    Moe();
    Dense();
    Mtp(c);
    std::cout << "mistral5 runtime plan: ok\n";
  } catch (const std::exception& e) {
    std::cerr << "mistral5 runtime plan: " << e.what() << '\n';
    return 1;
  }
  return 0;
}
