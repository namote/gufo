#include "src/models/mistral5/runtime/plan.hpp"

#include <stdexcept>

#include "src/families/decoder/blocks.hpp"
#include "src/families/decoder/trunk_plan.hpp"
#include "src/kernels/rocm/attention/selected_shape.hpp"

namespace gufo::models::mistral5::runtime {

namespace decoder = families::decoder;
using core::plan::Format;

LaunchList ForwardList(const Config& config) {
  auto trunk = decoder::TrunkPlan(config.Decoder()).graph;
  const Buffer tokens{"tokens", 0, Format::kI32}, residual{"residual"},
      hidden{"hidden"}, logits{"logits"};
  LaunchList list;
  list.inputs.push_back(tokens);
  for (const auto& b : trunk.inputs)
    if (b != residual)
      list.inputs.push_back(b);
  list.Add("embed", {tokens}, {residual});
  for (auto& op : trunk.launches)
    list.launches.push_back(std::move(op));
  list.Add("readout", {residual}, {hidden});
  list.Add("head", {hidden}, {logits});
  list.outputs = {logits, hidden};
  for (const auto& b : trunk.outputs)
    if (b != residual)
      list.outputs.push_back(b);
  return list;
}

LaunchList MixerVisitList(bool shortcut) {
  const Buffer residual{"residual"}, mixed{"mixed"}, block{"block"},
      sc{"shortcut"};
  LaunchList list{{residual}, {residual}, {}};
  list.Add("read", {residual}, {mixed});
  // The expert block routes the streams as they stand before the mixer.
  if (shortcut) {
    list.Add("shortcut", {residual}, {sc});
    list.outputs.push_back(sc);
  }
  list.Add("mixer", {mixed}, {block});
  list.Add("write", {residual, block}, {residual});
  return list;
}

LaunchList FeedVisitList(bool shortcut) {
  const Buffer residual{"residual"}, mix{"mix"}, sc{"shortcut"},
      result{"ffn result"};
  LaunchList list{{residual}, {residual}, {}};
  if (shortcut)
    list.inputs.push_back(sc);
  list.Add("read", {residual}, {mix});
  list.Add("ffn", shortcut ? std::vector<Buffer>{mix, sc} : std::vector{mix},
           {result});
  list.Add("write", {residual, result}, {residual});
  return list;
}

AttentionWidths AttentionWidthsOf(const Config& c) {
  const auto query = c.attention.heads * c.attention.head_dim;
  const auto& index = c.attention.indexer;
  return {
      c.hidden,   query,          c.attention.kv_heads * c.attention.head_dim,
      query,      index.head_dim, index.heads * index.head_dim,
      index.heads};
}

unsigned TokenIndexSelection::Width(Buffer b, const AttentionWidths& w) const {
  if (b == iq)
    return w.index_queries;
  if (b == ik || b == blocks)
    return w.index;
  if (b == iw)
    return w.index_heads;
  return b == mask ? 0U : w.hidden;
}

AttentionLayout SelectAttention(const Config& c, PassClass pass) {
  AttentionLayout a;
  a.sparse = pass.sparse;
  a.wmma = pass.prefill && !pass.sparse &&
           hip::attention::WmmaPrefillKernel(
               c.attention.heads, c.attention.kv_heads, c.attention.head_dim) !=
               hip::attention::WmmaPrefill::kNone;
  return a;
}

Program AttentionProgram(const Config& c, PassClass pass,
                         const KernelTable& kernels) {
  return decoder::AttentionLaunches(SelectAttention(c, pass), kernels,
                                    AttentionWidthsOf(c), kPerQuery,
                                    TokenIndexSelection{pass.sparse});
}

Program AttentionCacheProgram(const KernelTable& kernels) {
  const Buffer x{"mixed"}, k{"k"}, v{"v"}, cache{"kv", 0, Format::kF16};
  const TokenIndexSelection selection{false};
  LaunchList list{{x, cache}, {cache, selection.blocks}, {}};
  selection.Inputs(list);
  const auto op = [&](std::string_view name, std::vector<Buffer> reads,
                      std::vector<Buffer> writes) {
    list.Add(name, std::move(reads), std::move(writes));
  };
  op("project_k", {x}, {k});
  op("project_v", {x}, {v});
  op("store_k", {k, cache}, {cache});
  op("store_v", {v, cache}, {cache});
  selection.EmitIndex(op, x);
  return core::plan::BuildPlan(std::move(list), kernels);
}

LaunchList MtpList(bool full) {
  const Buffer tokens{"tokens", 0, Format::kI32}, previous{"previous hidden"},
      embedding{"embedding"}, joined{"joined"}, x{"x"}, mixed{"mixed"},
      cache{"kv", 0, Format::kF16}, index{"index blocks", 0, Format::kF16},
      block{"block"}, res{"residual"}, mix{"mix"}, sc{"shortcut"},
      ffn{"ffn result"}, out{"mtp hidden"}, logits{"logits"};
  LaunchList list{{tokens, previous, cache, index}, {cache, index}, {}};
  list.Add("embed", {tokens}, {embedding});
  list.Add("joined", {embedding, previous}, {joined});
  list.Add("project", {joined}, {x});
  list.Add("attention_norm", {x}, {mixed});
  if (!full) {
    list.Add("cache", {mixed, cache, index}, {cache, index});
    return list;
  }
  list.Add("attention", {mixed, cache, index}, {block, cache, index});
  list.Add("residual", {x, block}, {res});
  list.Add("ffn_norm", {res}, {mix});
  list.Add("shortcut_norm", {x}, {sc});
  list.Add("ffn", {mix, sc}, {ffn});
  list.Add("combine", {res, ffn}, {out});
  list.Add("head", {out}, {logits});
  list.outputs.insert(list.outputs.end(), {out, logits});
  return list;
}

PassClass PassClassOf(std::uint32_t rows, std::uint32_t end,
                      std::uint32_t top_k, bool verify) {
  return {!verify && rows > 1, hip::attention::SparseSelection(end, top_k)};
}

decoder::GdnGeometry GdpGeometry(const Config& c) {
  const auto& g = c.gdp;
  decoder::GdnGeometry geometry;
  geometry.hidden = c.hidden;
  geometry.channels = g.heads * g.qk_head_dim * (1 + g.householder) +
                      g.heads * g.householder * g.v_head_dim;
  geometry.value = g.heads * g.v_head_dim;
  geometry.alpha_rows = g.heads * (1 + g.householder);
  geometry.out_rows = c.hidden;
  geometry.input = decoder::GdnInput::kSeparate;
  geometry.conv = true;
  return geometry;
}

unsigned GdpKey(PassClass pass) {
  return decoder::kGdnProject | (pass.prefill ? decoder::kGdnPrefill : 0U);
}

Program GdpProgram(const Config& c, PassClass pass,
                   const KernelTable& kernels) {
  const auto geometry = GdpGeometry(c);
  return decoder::BuildGdnPlan(
      geometry, decoder::SelectGdnPlan(geometry, GdpKey(pass)), kernels);
}

decoder::MoeFeatures MoeFeaturesOf() {
  decoder::MoeFeatures f;
  f.latent = true;
  f.ungated = true;
  f.wmma = true;
  return f;
}

unsigned MoeKey(PassClass pass) {
  return pass.prefill ? decoder::PrefillMoe : 0U;
}

Program MoeProgram(PassClass pass, const KernelTable& kernels) {
  const auto f = MoeFeaturesOf();
  return decoder::BuildMoePlan(f, decoder::SelectMoe(f, MoeKey(pass)), kernels);
}

Program DenseFfnProgram(const KernelTable& kernels) {
  const Buffer x{"mix"}, act{"activation"}, out{"ffn result"};
  LaunchList list{{x}, {out}, {}};
  const decoder::RowLaunch op{};
  // The up projection's epilogue applies the clamped squared ReLU.
  decoder::AppendDenseMlp(
      list, {.gate = op("up", {x}, {act}), .down = op("down", {act}, {out})});
  return core::plan::BuildPlan(std::move(list), kernels);
}

unsigned DenseKey(PassClass pass) {
  return pass.prefill ? decoder::DenseMatrix | decoder::DensePrefill : 0U;
}

namespace {
constexpr std::string_view kForward[]{"embed",        "recurrent", "attention",
                                      "feed forward", "readout",   "head"};
constexpr std::string_view kVisit[]{"read", "shortcut", "mixer", "ffn",
                                    "write"};
constexpr std::string_view kAttention[]{
    "project_q",     "project_k", "project_v",   "prefetch",   "store_k",
    "store_v",       "index_key", "store_index", "index_norm", "index_query",
    "index_weights", "select",    "wmma_dense",  kPerQuery,    "output"};
constexpr std::string_view kGdp[]{"qkv",   "gate",       "prefetch",
                                  "alpha", "recurrence", "out"};
constexpr std::string_view kMoe[]{
    "router",       "topk",          "shared_up",   "shared_down",
    "latent_down",  "route_tiles",   "ungated_up",  "ungated_down",
    "epilogue_vec", "compact",       "half_input",  "wmma_gate",
    "wmma_down",    "epilogue_half", "latent_norm", "latent_up"};
constexpr std::string_view kDense[]{"up", "down"};
constexpr std::string_view kProjection[]{"pack_rows", "vec", "tile",
                                         "tiled_gemm"};
constexpr std::string_view kMtp[]{
    "embed",         "joined",    "project",  "attention_norm",
    "cache",         "attention", "residual", "ffn_norm",
    "shortcut_norm", "ffn",       "combine",  "head"};
}  // namespace

std::span<const std::string_view> ForwardKernels() {
  return kForward;
}
std::span<const std::string_view> VisitKernels() {
  return kVisit;
}
std::span<const std::string_view> AttentionKernels() {
  return kAttention;
}
std::span<const std::string_view> GdpKernels() {
  return kGdp;
}
std::span<const std::string_view> MoeKernels() {
  return kMoe;
}
std::span<const std::string_view> DenseFfnKernels() {
  return kDense;
}
std::span<const std::string_view> ProjectionKernels() {
  return kProjection;
}
std::span<const std::string_view> MtpKernels() {
  return kMtp;
}

}  // namespace gufo::models::mistral5::runtime
