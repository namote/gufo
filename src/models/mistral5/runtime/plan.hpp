#ifndef GUFO_MODELS_MISTRAL5_RUNTIME_PLAN_HPP_
#define GUFO_MODELS_MISTRAL5_RUNTIME_PLAN_HPP_

// The launch lists of one Mistral 5 pass, host only and CPU-testable. The
// trunk is the shared decoder plan (families/decoder TrunkPlan over
// Config::Decoder(), wide residual). Each trunk visit lowers to its visit
// list (residual read, mixer or feed-forward block, residual write), and each
// block to its shared family program:
//
//   GDP mixer        families/decoder BuildGdnPlan (separate projections)
//   sparse MQA       families/decoder AttentionLaunches (no gate, no Q/K
//                    norm, no rotary) with this model's token indexer
//   latent MoE       families/decoder BuildMoePlan (latent, ungated)
//   dense FFN        up (clamped ReLU^2), down
//   Q8_0 projection  families/decoder DensePlans
//
// The executor binds every name below to a launch of a shared kernel.

#include <cstdint>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

#include "src/core/text/launch_plan.hpp"
#include "src/families/decoder/attention.hpp"
#include "src/families/decoder/moe.hpp"
#include "src/families/decoder/projection.hpp"
#include "src/families/decoder/recurrent.hpp"
#include "src/models/mistral5/config.hpp"

namespace gufo::models::mistral5::runtime {

using core::plan::BoundLaunch;
using core::plan::Buffer;
using core::plan::KernelTable;
using core::plan::LaunchList;
using Program = std::vector<BoundLaunch>;

/// The structural inputs of a pass: a prompt chunk (matrix rows) or one
/// decode row, and whether any query of the pass sees more causal positions
/// than the indexer keeps (attention::SparseSelection). Row counts and
/// positions are operands, not plan inputs.
struct PassClass {
  bool prefill{};
  bool sparse{};
  /// Several sessions' rows (Session::ForwardBatch): their recurrences run
  /// as one batched launch (decoder::kGdnSessions).
  bool sessions{};
  auto operator<=>(const PassClass&) const = default;
};

// ---------------------------------------------------------------- trunk

/// The pass: embed the tokens into the wide streams, every trunk visit,
/// then the readout (final norm) and the F32 output head.
/// `routed_beside_mixer`: an expert block reads its shortcut row in the
/// trunk ("shortcut") and runs its MoE program's routed part (SplitRouted)
/// on the side lane ("routed") beside the mixer, forked after the mixer's
/// read ("mixer read"); its mixer visit is then MixerRestList, and its
/// feed-forward visit splits into "feed forward" (FeedSharedList) and,
/// joined, "feed finish" (FeedFinishList).
LaunchList ForwardList(const Config& config, bool routed_beside_mixer);
/// A mixer visit: its connection's read and norm, for an expert block also
/// the shortcut read of the streams before the mixer, the mixer, the write.
LaunchList MixerVisitList(bool shortcut);
/// A mixer visit after its read: the mixer and the write.
LaunchList MixerRestList();
/// A feed-forward visit: read and norm, the block, the write. An expert
/// block's MoE program returns the shared expert's rows beside its result
/// (MoeKey's DeferredResult): "add" sums them, which the wide write takes
/// as its addend ("write_sum", VisitRules).
LaunchList FeedVisitList(bool shortcut);
/// An expert block's feed-forward visit beside its routed part: read and
/// norm, the MoE program's shared part; then, after the join, the shared add
/// and the write (the routed part returns the result: SplitRouted leaves no
/// finish for a program that returns the shared rows).
LaunchList FeedSharedList();
LaunchList FeedFinishList();
/// Visit rewrite rules: an "add" of the shared rows into the result that
/// only the following "write" reads becomes that write's addend
/// (hip::residual::LaunchWideWrite `extra`, any WideWriteShape).
std::span<const core::plan::Rewrite> VisitRules();

/// A pass's class: prompt chunks of more than one row take the matrix
/// routes; decode rows and verification rows (anchor and drafts, whose
/// recurrent updates are recorded for rollback) take the row routes. The
/// pass is sparse when its last query (position end - 1) sees more causal
/// positions than the indexer keeps.
PassClass PassClassOf(std::uint32_t rows, std::uint32_t end,
                      std::uint32_t top_k, bool verify);

// ------------------------------------------------------------ attention

/// The fields families::decoder::AttentionLaunches reads. Mistral 5's MQA
/// has no output gate, no Q/K norm and no rotary.
struct AttentionLayout {
  bool gated{}, queries{}, packed_gate{}, prepared{}, qkv_fused{}, qk_norm{},
      rotary{}, kvarn{}, output{true}, sparse{}, staged{}, side{}, ready{},
      stacked{}, grouped{}, terms{}, wmma{}, last{}, gathered{}, q8{},
      rotated{}, prefetch{true};
  unsigned q8_inputs{};
  auto operator<=>(const AttentionLayout&) const = default;
};
struct AttentionWidths {
  std::uint32_t hidden{}, query{}, kv{}, packed{}, index{}, index_queries{},
      index_heads{};
};
AttentionWidths AttentionWidthsOf(const Config& config);
/// No pass prefetches the output projection (`prefetch`, also the GDP
/// geometry's): prompt chunks read each weight at matrix rates, and decode
/// and verification passes run the routed experts beside the mixer
/// (ForwardList), which keep DRAM busy through the mixer's latency-bound
/// kernels; there the prefetch cost 0.08 ms a token (GFX1151-KNOWHOW,
/// Mistral 5 Nano single-session decode).
/// Prompt chunks take the causal WMMA tile when its head geometry
/// (attention::WmmaPrefillKernel) accepts the MQA; sparse ones its masked
/// form over the indexer's single-token selection while the session's
/// `context` lies within its mask extent (WmmaPrefillContextLimit at
/// kWmmaTokenRatio). Decode rows and longer sparse contexts take the
/// per-query kernel.
AttentionLayout SelectAttention(const Config& config, PassClass pass,
                                std::uint32_t context, bool kvarn = false);
/// Names the per-query launch in the attention program.
inline constexpr std::string_view kPerQuery = "per_query";

/// Token-level indexer (ratio 1): raw keys from the mixer input, LayerNorm
/// at store time into the F16 key rows; when the pass is sparse, queries from
/// the LayerNorm of the input, signed head weights, and the selection mask.
struct TokenIndexSelection {
  bool sparse;
  const Buffer x{"mixed"}, xn{"index input"}, ik{"index keys"},
      iq{"index queries"}, iw{"index weights"},
      blocks{"index blocks", 0, core::plan::Format::kF16},
      mask{"selection mask", 0, core::plan::Format::kI32};
  void Inputs(LaunchList& graph) const { graph.inputs.push_back(blocks); }
  unsigned Width(Buffer b, const AttentionWidths& w) const;
  template<class Emit>
  void EmitIndex(Emit op, Buffer input) const {
    op("index_key", {input}, {ik});
    op("store_index", {ik, blocks}, {blocks});
    if (!sparse)
      return;
    op("index_norm", {input}, {xn});
    op("index_query", {xn}, {iq});
    op("index_weights", {input}, {iw});
    op("select", {iq, blocks, iw}, {mask});
  }
};
Program AttentionProgram(const Config& config, PassClass pass,
                         std::uint32_t context, const KernelTable& kernels,
                         bool kvarn = false);
/// The attention cache rows only: K/V and the indexer's normalized keys of
/// every row, no query, selection or output. The MTP module's rows whose
/// output no later step reads (DEFINITION h: a later query attends to their
/// keys, nothing reads their MoE or head) take it.
Program AttentionCacheProgram(const KernelTable& kernels);

// ------------------------------------------------------------------ MTP

/// The MTP module over rows of (token, previous hidden): the target's final
/// post-norm hidden at depth 1, the previous depth's output after it
/// (DEFINITION h). e = RMSNorm_e(Emb(token)), hh = RMSNorm_h(h_prev),
/// x = mtp_linear([e; hh]), res = x + Attn(RMSNorm_attention(x)),
/// h_out = RMSNorm_mtp(res + Routed(RMSNorm_shortcut(x)) +
/// Shared(RMSNorm_ffn(res))), logits = head(h_out). Single residual stream,
/// the module's own MQA and indexer cache. `full` runs every step; otherwise
/// the pass stores only its rows' attention cache (AttentionCacheProgram):
/// the rows a later query attends to whose outputs nothing reads.
LaunchList MtpList(bool full, bool vision = false);

// ------------------------------------------------------------------ GDP

families::decoder::GdnGeometry GdpGeometry(const Config& config);
unsigned GdpKey(PassClass pass);
Program GdpProgram(const Config& config, PassClass pass,
                   const KernelTable& kernels);

// ------------------------------------------------------------------ MoE

/// Latent ungated experts. Prompt chunks take the F16 WMMA expert tiles
/// (MXFP4 rows, hip::moe::ProjectHalfTiles), decode rows the MXFP4 tile
/// GEMV.
families::decoder::MoeFeatures MoeFeaturesOf();
/// `to_write`: the result feeds a trunk residual write, which adds the
/// returned shared rows (DeferredResult); the MTP block adds them itself.
unsigned MoeKey(PassClass pass, bool to_write);
Program MoeProgram(PassClass pass, const KernelTable& kernels, bool to_write);
/// A MoE program in three parts: `routed`, the launches that read only the
/// shortcut rows (router, selection, latent down projection, routed
/// experts, their weighted sum and norm: core::plan::SplitReady); `shared`,
/// the rest up to the first launch reading a routed write (shared expert);
/// `finish`, the remainder (latent up projection and shared add; empty when
/// the program returns the shared rows: the latent up projection reads only
/// the routed rows and runs with them).
struct RoutedMoe {
  Program routed, shared, finish;
};
RoutedMoe SplitRouted(const Program& moe);

// ------------------------------------------------------------ dense FFN

/// Row passes: the up projection's activation writes the down projection's
/// packed Q8_1 rows ("up_q8", "down_q8"); prompt chunks keep float rows.
Program DenseFfnProgram(PassClass pass, const KernelTable& kernels);

// ----------------------------------------------------- dense projections

/// Q8_0 projection rows of a pass (families::decoder::DensePlans keys).
unsigned DenseKey(PassClass pass);
inline constexpr families::decoder::DenseGeometry kQ8Projection{
    families::decoder::DenseWeight::kQ8};
/// Prompt-pass Q8_0 projections whose shape takes the F16 tiles (the shared
/// rule hip::w8a8::Q8HalfTiles): F16 rows and the Q8_0 x F16 GEMM.
inline constexpr families::decoder::DenseGeometry kQ8HalfProjection{
    families::decoder::DenseWeight::kQ8, false, true};

/// Every kernel name the programs above may bind, per program; the executor
/// binds each and the plan tests check the programs against these sets.
std::span<const std::string_view> ForwardKernels();
std::span<const std::string_view> VisitKernels();
std::span<const std::string_view> AttentionKernels();
std::span<const std::string_view> GdpKernels();
std::span<const std::string_view> MoeKernels();
std::span<const std::string_view> DenseFfnKernels();
std::span<const std::string_view> ProjectionKernels();
std::span<const std::string_view> MtpKernels();

}  // namespace gufo::models::mistral5::runtime

#endif  // GUFO_MODELS_MISTRAL5_RUNTIME_PLAN_HPP_
