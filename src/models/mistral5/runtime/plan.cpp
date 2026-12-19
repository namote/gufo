#include "src/models/mistral5/runtime/plan.hpp"

#include <algorithm>
#include <stdexcept>

#include "src/families/decoder/blocks.hpp"
#include "src/families/decoder/trunk_plan.hpp"
#include "src/kernels/rocm/attention/selected_shape.hpp"

namespace gufo::models::mistral5::runtime {

namespace decoder = families::decoder;
using core::plan::Format;

namespace {
void Embed(LaunchList& plan, Buffer tokens, Buffer output, bool vision) {
  plan.Add("embed", {tokens}, {output});
  if (vision) {
    const Buffer images{"image features"};
    plan.inputs.push_back(images);
    plan.Add("insert images", {images, output}, {output});
  }
}
}  // namespace

LaunchList ForwardList(const Config& config, bool routed_beside_mixer) {
  auto trunk = decoder::TrunkPlan(config.Decoder()).graph;
  const Buffer tokens{"tokens", 0, Format::kI32}, residual{"residual"},
      hidden{"hidden"}, logits{"logits"}, shortcut{"shortcut input"};
  LaunchList list;
  list.inputs.push_back(tokens);
  for (const auto& b : trunk.inputs)
    if (b != residual)
      list.inputs.push_back(b);
  Embed(list, tokens, residual, config.vision.has_value());
  for (auto& op : trunk.launches) {
    // The mixer of an expert block publishes the streams' shortcut row;
    // the experts' routed part reads only that row, so it can run on the
    // side lane beside the mixer, joined before the feed-forward visit.
    // It forks after the mixer's own read (a fork before it measured
    // 28.16 against 27.80 ms per token).
    const auto published = std::ranges::find(op.writes, shortcut);
    if (routed_beside_mixer && published != op.writes.end()) {
      op.writes.erase(published);
      const Buffer mixed{"mixed"};
      list.Add("mixer read", {residual}, {mixed}, op.layer);
      op.reads.push_back(mixed);
      list.Add("shortcut", {residual}, {shortcut}, op.layer);
      const Buffer weights{"weights", op.layer, Format::kBytes};
      list.Add("routed", {weights, shortcut}, {{"routed"}}, op.layer,
               core::plan::Shape::PassRows(), core::plan::Lane::kSide);
    }
    if (routed_beside_mixer &&
        std::ranges::find(op.reads, shortcut) != op.reads.end()) {
      // The visit's read and shared expert run before the join (the
      // routed part ends in the latent up projection); the shared add and
      // the write after it.
      // One physical buffer serves every block: unindexed slots let the
      // lane validation see the reuse.
      const Buffer shared{"shared"};
      std::erase(op.reads, shortcut);
      auto finish = op;
      op.writes = {shared};
      list.launches.push_back(std::move(op));
      finish.kernel = "feed finish";
      finish.reads.insert(finish.reads.end(), {shared, Buffer{"routed"}});
      finish.join_before = true;
      list.launches.push_back(std::move(finish));
      continue;
    }
    list.launches.push_back(std::move(op));
  }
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

LaunchList MixerRestList() {
  const Buffer residual{"residual"}, mixed{"mixed"}, block{"block"};
  LaunchList list{{residual, mixed}, {residual}, {}};
  list.Add("mixer", {mixed}, {block});
  list.Add("write", {residual, block}, {residual});
  return list;
}

LaunchList FeedVisitList(bool shortcut) {
  const Buffer residual{"residual"}, mix{"mix"}, sc{"shortcut"},
      result{"ffn result"}, shared{"shared"};
  LaunchList list{{residual}, {residual}, {}};
  if (shortcut)
    list.inputs.push_back(sc);
  list.Add("read", {residual}, {mix});
  if (shortcut) {
    list.Add("ffn", {mix, sc}, {result, shared});
    list.Add("add", {result, shared}, {result});
  } else
    list.Add("ffn", {mix}, {result});
  list.Add("write", {residual, result}, {residual});
  return list;
}

LaunchList FeedSharedList() {
  const Buffer residual{"residual"}, mix{"mix"}, shared{"shared"};
  LaunchList list{{residual}, {shared}, {}};
  list.Add("read", {residual}, {mix});
  list.Add("ffn_shared", {mix}, {shared});
  return list;
}

LaunchList FeedFinishList() {
  // The routed part returned the result (the latent up projection reads
  // only routed rows); the visit adds the shared rows and writes.
  const Buffer residual{"residual"}, shared{"shared"}, result{"ffn result"};
  LaunchList list{{residual, shared, result}, {residual}, {}};
  list.Add("add", {result, shared}, {result});
  list.Add("write", {residual, result}, {residual});
  return list;
}

std::span<const core::plan::Rewrite> VisitRules() {
  using core::plan::Launch;
  static constexpr std::string_view pattern[]{"add", "write"};
  static constexpr core::plan::Rewrite rules[]{
      {pattern, [](std::span<const Launch> ops) -> std::optional<Launch> {
         const auto& add = ops[0];
         const auto& write = ops[1];
         // The add's sum is the write's update; its other operand becomes
         // the write's addend.
         if (add.reads.size() != 2 || add.writes.size() != 1 ||
             add.reads[0] != add.writes[0] || write.reads.size() != 2 ||
             write.reads[1] != add.writes[0])
           return std::nullopt;
         auto fused = write;
         fused.kernel = "write_sum";
         fused.reads.push_back(add.reads[1]);
         return fused;
       }}};
  return rules;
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

AttentionLayout SelectAttention(const Config& c, PassClass pass,
                                std::uint32_t context, bool kvarn) {
  AttentionLayout a;
  a.kvarn = kvarn;
  a.sparse = pass.sparse;
  a.prefetch = false;
  // Row passes project Q, K and V from one packed copy of the input.
  a.q8_inputs = pass.prefill ? 0U : 7U;
  const auto& h = c.attention;
  a.wmma = pass.prefill &&
           hip::attention::WmmaPrefillKernel(h.heads, h.kv_heads, h.head_dim) !=
               hip::attention::WmmaPrefill::kNone &&
           (!pass.sparse || context <= hip::attention::WmmaPrefillContextLimit(
                                           h.heads, h.kv_heads, h.head_dim,
                                           hip::attention::kWmmaTokenRatio));
  return a;
}

Program AttentionProgram(const Config& c, PassClass pass, std::uint32_t context,
                         const KernelTable& kernels, bool kvarn) {
  return decoder::AttentionLaunches(SelectAttention(c, pass, context, kvarn),
                                    kernels, AttentionWidthsOf(c), kPerQuery,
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

LaunchList MtpList(bool full, bool vision) {
  const Buffer tokens{"tokens", 0, Format::kI32}, previous{"previous hidden"},
      embedding{"embedding"}, joined{"joined"}, x{"x"}, mixed{"mixed"},
      cache{"kv", 0, Format::kF16}, index{"index blocks", 0, Format::kF16},
      block{"block"}, res{"residual"}, mix{"mix"}, sc{"shortcut"},
      ffn{"ffn result"}, out{"mtp hidden"}, logits{"logits"};
  LaunchList list{{tokens, previous, cache, index}, {cache, index}, {}};
  Embed(list, tokens, embedding, vision && !full);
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
  // No output prefetch (rule in plan.hpp, SelectAttention).
  geometry.prefetch = false;
  // Decode and verification passes: the input quantized once for both
  // projections, the decay/beta projection inside the recurrence launch,
  // the recurrence writing the output projection's packed rows.
  geometry.fused_alpha = true;
  geometry.q8 = true;
  geometry.q8_inputs = 3;
  return geometry;
}

unsigned GdpKey(PassClass pass) {
  return decoder::kGdnProject | (pass.prefill ? decoder::kGdnPrefill : 0U) |
         (pass.sessions ? decoder::kGdnSessions : 0U);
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
  f.packed_activation = true;
  return f;
}

unsigned MoeKey(PassClass pass, bool to_write) {
  return (pass.prefill ? decoder::PrefillMoe : 0U) |
         (to_write ? decoder::DeferredResult : 0U);
}

Program MoeProgram(PassClass pass, const KernelTable& kernels, bool to_write) {
  const auto f = MoeFeaturesOf();
  return decoder::BuildMoePlan(f, decoder::SelectMoe(f, MoeKey(pass, to_write)),
                               kernels);
}

RoutedMoe SplitRouted(const Program& moe) {
  const Buffer shortcut{"shortcut"};
  auto [routed, rest] =
      core::plan::SplitReady<BoundLaunch>(moe, std::span(&shortcut, 1));
  // The shared part ends at the first launch that reads a routed write.
  const auto reads_routed = [&](const BoundLaunch& op) {
    return std::ranges::any_of(op.reads, [&](Buffer b) {
      return std::ranges::any_of(routed, [&](const BoundLaunch& r) {
        return std::ranges::find(r.writes, b) != r.writes.end();
      });
    });
  };
  const auto cut = std::ranges::find_if(rest, reads_routed);
  RoutedMoe split{std::move(routed), Program(rest.begin(), cut),
                  Program(cut, rest.end())};
  // A program that returns its result whole from the routed part (the
  // shared rows added by the consumer) has no finish; its consumer joins.
  // The routed part runs on the side lane until the finish joins it: the
  // shared part may not touch what the routed part reads or writes.
  std::vector<core::plan::Launch> lanes;
  for (const auto* part : {&split.routed, &split.shared, &split.finish})
    for (const auto& op : *part) {
      core::plan::Launch l{"", op.shape, op.reads, op.writes, op.layer};
      l.lane = part == &split.routed ? core::plan::Lane::kSide
                                     : core::plan::Lane::kMain;
      l.join_before = part == &split.finish && &op == &part->front();
      lanes.push_back(std::move(l));
    }
  if (split.routed.empty())
    throw std::logic_error("MoE program has no routed part");
  if (split.finish.empty()) {
    core::plan::Launch join{};
    join.join_before = true;
    lanes.push_back(std::move(join));
  }
  core::plan::ValidateLanes(lanes);
  return split;
}

Program DenseFfnProgram(PassClass pass, const KernelTable& kernels) {
  // The up projection's epilogue applies the clamped squared ReLU; on row
  // passes it writes the down projection's packed rows.
  const bool rows = !pass.prefill;
  const Buffer x{"mix"}, out{"ffn result"},
      act{"activation", 0, rows ? Format::kQ8 : Format::kF32};
  LaunchList list{{x}, {out}, {}};
  const decoder::RowLaunch op{};
  decoder::AppendDenseMlp(
      list, {.gate = op(rows ? "up_q8" : "up", {x}, {act}),
             .down = op(rows ? "down_q8" : "down", {act}, {out})});
  return core::plan::BuildPlan(std::move(list), kernels);
}

unsigned DenseKey(PassClass pass) {
  return pass.prefill ? decoder::DenseMatrix | decoder::DensePrefill : 0U;
}

namespace {
constexpr std::string_view kForward[]{
    "embed",       "insert images", "mixer read", "shortcut",
    "routed",      "recurrent",     "attention",  "feed forward",
    "feed finish", "readout",       "head"};
constexpr std::string_view kVisit[]{"read",  "shortcut",   "mixer",
                                    "ffn",   "ffn_shared", "add",
                                    "write", "write_sum"};
constexpr std::string_view kAttention[]{
    "project_q",    "project_k",      "project_v",   "store_k",
    "store_v",      "index_key",      "store_index", "index_norm",
    "index_query",  "index_weights",  "rotate_kv",   "quant_boundary",
    "rotate_q",     "rotate_context", "select",      "wmma_dense",
    "wmma_sparse",  kPerQuery,        "output",      "quantize",
    "project_q8_q", "project_q8_k",   "project_q8_v"};
constexpr std::string_view kGdp[]{
    "qkv",      "gate",   "alpha",   "recurrence",       "out",
    "quantize", "qkv_q8", "gate_q8", "recurrence_alpha", "out_q8"};
constexpr std::string_view kMoe[]{
    "router",      "topk",       "shared_up",    "shared_down",   "latent_down",
    "route_tiles", "ungated_up", "ungated_down", "epilogue_vec",  "compact",
    "half_input",  "wmma_gate",  "wmma_down",    "epilogue_half", "latent_norm",
    "latent_up",   "shared_add", "shared_up_q8", "shared_down_q8"};
constexpr std::string_view kDense[]{"up", "down", "up_q8", "down_q8"};
constexpr std::string_view kProjection[]{"pack_rows",  "vec",  "tile",
                                         "tiled_gemm", "half", "half_gemm"};
constexpr std::string_view kMtp[]{
    "embed", "insert images", "joined",   "project",  "attention_norm",
    "cache", "attention",     "residual", "ffn_norm", "shortcut_norm",
    "ffn",   "combine",       "head"};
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
