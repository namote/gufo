// Gated DeltaNet (linear attention) layers and their state commit.

#include "src/families/decoder/operands.hpp"
#include "src/families/decoder/recurrent.hpp"
#include "src/kernels/rocm/recurrent/projection_registry.hpp"
#include "src/models/qwen4exp/runtime/executor_internal.hpp"

namespace decoder = gufo::families::decoder;
namespace gufo::models::qwen4exp::rocm {
using namespace decoder;

namespace {
namespace recurrent = hip::recurrent;
constexpr auto kConvolution = recurrent::DeltaConvolutionEntry(DenseF16SsmGemm);
constexpr recurrent::ProjectionRegistry<decltype(&DenseF16SsmGemm)>
    kConvolutionRegistry({&kConvolution, 1});
constexpr auto kTiledOutput = recurrent::DeltaTiledOutputEntry(W8A8Gemm);
constexpr recurrent::ProjectionRegistry<decltype(&W8A8Gemm)>
    kTiledOutputRegistry({&kTiledOutput, 1});
}  // namespace

struct Executor::GdnPrograms {
  struct Layer {
    unsigned term_key{};
    const GdnPlanSet* plans{};
    bool packed{};
    decltype(&DenseF16SsmGemm) convolve{};
    decltype(&W8A8Gemm) project_tiled{};
    RecurrentInputs<Scratch> inputs;
    Exl3InputSlabs decode_slab{};
    const std::uint16_t* prefill_suh{};
    WeightType alpha_type{};
  };
  std::map<GdnGeometry, GdnPlanSet> shapes;
  std::vector<Layer> layers;
};

struct Executor::GdnRun {
  Executor& e;
  const DeviceLayer& l;
  Session::LinearState& state;
  const GdnPrograms::Layer& layer;
  const GdnRecipe& recipe;
  const float* x;
  float* out;
  std::uint32_t n_tokens;
  bool speculative;
  std::string* error_msg;
  GdnCheckpoint checkpoint;
  GdnChain chain;
  const std::uint16_t* mixed_rotated;
  std::uint16_t* prefill_slab;
  ConvertedRows mixed;
  Q8Input xq{};
  hipEvent_t z_ready{};
  Exl3InputSlabs out_slabs{};

  ~GdnRun() {
    if (z_ready)
      (void)hipStreamWaitEvent(e.stream_, z_ready, 0);
  }
  const auto& c() const { return e.config(); }
  ProjectionLaunch main() const { return {e.stream_, e.exl3_, nullptr, mixed}; }

  bool alpha_side() {
    return e.Dense(
        {e.runtime_.projection.stream(), e.exl3_side_, nullptr, mixed},
        l.ssm_alpha_beta, x, e.s_.alpha_beta, n_tokens, error_msg);
  }
  void half_input() {
    if (!mixed.half) {
      e.PrepareHalfInput(e.stream_, x, n_tokens, l.ssm_in.cols);
      mixed.half = static_cast<const __half*>(e.s_.x_half);
    }
  }
  bool convolve() {
    if (!layer.convolve(l.ssm_in.data, mixed.half, l.ssm_conv1d.f32(),
                        state.conv_state, e.s_.qkvz, e.s_.conv_scratch,
                        n_tokens, l.ssm_in.rows, l.ssm_in.cols,
                        c().SsmConvChannels(), c().ssm_conv_kernel, e.stream_,
                        checkpoint.tokens, e.runtime_.projection.stream(),
                        e.runtime_.projection.start())) {
      AssignError(error_msg, "fused SSM convolution launch failed");
      return false;
    }
    if (!Check(hipEventRecord(e.runtime_.projection.done(),
                              e.runtime_.projection.stream()),
               "side stream join", error_msg)) {
      (void)hipStreamSynchronize(e.runtime_.projection.stream());
      return false;
    }
    z_ready = e.runtime_.projection.done();
    return true;
  }
  bool packed_projection() {
    return e.DenseImpl(main(), l.ssm_in, x, e.s_.qkvz, n_tokens, error_msg);
  }
  bool grouped() {
    return e.Exl3GroupImpl({&l.ssm_qkv, &l.ssm_gate}, {e.s_.qkv, e.s_.z}, x,
                           n_tokens, error_msg, 0, mixed_rotated);
  }
  bool quantize() {
    return e.Quantize(e.stream_, x, n_tokens, c().hidden_size, &xq, error_msg,
                      mixed.q8);
  }
  MixerProjection input() const {
    return {e, l, main(), x, xq, n_tokens, error_msg};
  }
  void prefetch() {
    e.PrefetchWeights(n_tokens, &e.DecodeMixerDown(l.hc_ffn),
                      kPrefetchMixerBytes, &l.ssm_out, kPrefetchOutputBytes);
  }
  bool alpha_main() {
    return e.DenseImpl(main(), l.ssm_alpha_beta, x, e.s_.alpha_beta, n_tokens,
                       error_msg);
  }
  bool terms() {
    return e.ProjectionTerms(
        e.stream_, e.InputTermWeights(l),
        {layer.packed && recipe.input != GdnInput::kConvolved ? e.s_.qkvz
                                                              : nullptr,
         layer.packed ? nullptr : e.s_.qkv, layer.packed ? nullptr : e.s_.z,
         recipe.alpha == GdnAlpha::kMain ? e.s_.alpha_beta : nullptr},
        x, n_tokens, error_msg);
  }

  unsigned half_stride() const {
    return recipe.output == GdnOutput::kHalfPadded ? l.ssm_out.cols + 32 : 0;
  }
  bool recur(bool fused_alpha) {
    const auto value_dim = c().SsmValueDim();
    const bool half = recipe.output == GdnOutput::kHalf ||
                      recipe.output == GdnOutput::kHalfPadded;
    const bool tiled = recipe.output == GdnOutput::kTiled;
    if (recipe.output == GdnOutput::kRotated) {
      out_slabs = layer.decode_slab;
      out_slabs.pass_rows = gufo::hip::Exl3FastPassRows(n_tokens);
    } else if (recipe.output == GdnOutput::kPrefillRotated) {
      out_slabs.suh[0] = layer.prefill_suh;
      out_slabs.out = prefill_slab;
      out_slabs.count = 1;
      out_slabs.pass_rows = n_tokens;
      out_slabs.k = value_dim;
      out_slabs.row_major = 1;
    }
    const auto& sc = e.s_;
    const auto& ab = l.ssm_alpha_beta;
    const auto [qkv, gate] = layer.inputs.Bind(sc);
    const auto& columns = layer.inputs.columns;
    if (!hip::recurrent::GatedDeltaNet(
            qkv, columns.first_stride, gate, columns.second_stride,
            sc.alpha_beta, l.ssm_conv1d.f32(), l.ssm_a.f32(), l.ssm_dt.f32(),
            l.ssm_norm.f32(), state.conv_state, sc.conv_scratch, sc.qn, sc.kn,
            sc.gdn_raw, state.state, sc.gdn_out, tiled ? sc.x_q8t : nullptr,
            speculative && !chain.ring ? state.state_snapshots : RollbackRows{},
            speculative ? state.conv_snapshots : RollbackRows{}, n_tokens,
            c().ssm_num_k_heads, c().ssm_num_v_heads, c().ssm_head_dim,
            c().ssm_conv_kernel, recipe.row_split,
            recipe.input == GdnInput::kConvolved, c().rms_eps, e.stream_,
            half ? reinterpret_cast<__half*>(sc.gdn_out) : nullptr, checkpoint,
            half_stride(),
            recipe.output == GdnOutput::kQ8 ? sc.gdn_q8_1 : nullptr, z_ready,
            e.format_.stable_conv, out_slabs.count ? &out_slabs : nullptr,
            e.options_.recurrent_state,
            e.stream_ != e.runtime_.projection.stream() ? e.gdn_fused_state_
                                                        : nullptr,
            fused_alpha ? GdnAlphaBeta{ab.data, layer.alpha_type, x, ab.cols,
                                       sc.alpha_beta}
                        : GdnAlphaBeta{},
            nullptr, chain)) {
      AssignError(error_msg, "DeltaNet launch failed");
      return false;
    }
    z_ready = nullptr;
    return true;
  }
  bool recurrence() { return recur(false); }
  bool recurrence_alpha() { return recur(true); }
  template<auto Gemm>
  bool project_half() {
    if (Gemm(l.ssm_out.data, reinterpret_cast<__half*>(e.s_.gdn_out), out,
             n_tokens, l.ssm_out.rows, l.ssm_out.cols, e.stream_,
             half_stride()))
      return true;
    AssignError(error_msg, "SSM output F16 GEMM failed");
    return false;
  }
  bool project_tiled() {
    if (layer.project_tiled(l.ssm_out.data, e.s_.x_q8t, out, n_tokens,
                            l.ssm_out.rows, l.ssm_out.cols, e.stream_))
      return true;
    AssignError(error_msg, "tiled SSM output projection failed");
    return false;
  }
  bool project_q8() {
    return e.Dense(
        {e.stream_, e.exl3_}, l.ssm_out,
        Q8Input{e.s_.gdn_out, e.s_.gdn_q8_1, n_tokens, c().SsmValueDim()}, out,
        error_msg);
  }
  bool project_float() {
    return e.Dense(
        {e.stream_, e.exl3_, out_slabs.count ? out_slabs.out : nullptr},
        l.ssm_out, e.s_.gdn_out, out, n_tokens, error_msg);
  }

  static core::plan::KernelTable Kernels() {
    using G = GdnRun;
    using core::plan::FamilyKernel;
    core::plan::KernelTable kernels{
        {"side_alpha", FamilyKernel<&G::alpha_side>},
        {"half_input", FamilyKernel<&G::half_input>},
        {"convolve", FamilyKernel<&G::convolve>},
        {"packed", FamilyKernel<&G::packed_projection>},
        {"grouped", FamilyKernel<&G::grouped>},
        {"quantize", FamilyKernel<&G::quantize>},
        {"prefetch", FamilyKernel<&G::prefetch>},
        {"alpha", FamilyKernel<&G::alpha_main>},
        {"terms", FamilyKernel<&G::terms>},
        {"recurrence", FamilyKernel<&G::recurrence>},
        {"recurrence_alpha", FamilyKernel<&G::recurrence_alpha>},
        {"out_half", FamilyKernel<&G::project_half<DenseF16Gemm>>},
        {"out_q8", FamilyKernel<&G::project_q8>},
        {"out_tiled", FamilyKernel<&G::project_tiled>},
        {"out", FamilyKernel<&G::project_float>}};
    MixerProjection::Bind<&G::input, &DeviceLayer::ssm_qkv, &Scratch::qkv>(
        kernels, "qkv", "qkv_q8");
    MixerProjection::Bind<&G::input, &DeviceLayer::ssm_gate, &Scratch::z>(
        kernels, "gate", "gate_q8");
    return kernels;
  }
};

void Executor::PrepareGdnPlans() {
  const auto& c = config();
  auto programs = std::make_shared<GdnPrograms>();
  const auto kernels = GdnRun::Kernels();
  const auto& layers = model_->layers();
  programs->layers.resize(layers.size());
  for (auto i : c.Decoder().StateLayers(true)) {
    const auto& l = layers[i];
    auto& loaded = programs->layers[i];
    const auto& ab = l.ssm_alpha_beta;
    const auto& w = l.ssm_out;
    const auto output = w.exl3;
    const auto terms = ResidentTerms(l);
    loaded.term_key =
        (terms & route::kSsmInputTerms ? kGdnAdaptInput | kGdnTerms : 0U) |
        (terms & route::kAlphaTerms ? kGdnAdaptAlpha | kGdnTerms : 0U) |
        (terms & route::RoleBit(adapt::MatrixRole::kSsmOut) ? kGdnAdaptOutput
                                                            : 0U);
    loaded.packed = !l.ssm_in.empty();
    loaded.inputs = BindRecurrentInputs(l);
    const DeviceTensor* const consumer[]{&w};
    loaded.decode_slab = Exl3Slabs(consumer, 1);
    const auto alpha_type = hip::gemm::PlainWeightType(ab.row_format());
    if (alpha_type)
      loaded.alpha_type = *alpha_type;
    const auto storage = ActivationStorage(w);
    const auto& in = l.ssm_in;
    if (route::DenseF16Shape(in.rows, in.cols) &&
        in.cols <= model_->max_half_cols())
      loaded.convolve = kConvolutionRegistry.Resolve(
          "delta_convolution", in.row_format(),
          {in.rows, in.cols, c.SsmConvChannels(), c.ssm_conv_kernel});
    loaded.project_tiled = kTiledOutputRegistry.Resolve(
        "delta_output", w.row_format(), {w.rows, w.cols, 0, 0});
    const auto half = route::SsmOutF16Supported(w.rows, w.cols);
    GdnGeometry geometry{
        .hidden = c.hidden_size,
        .channels = c.SsmConvChannels(),
        .value = c.SsmValueDim(),
        .alpha_rows = ab.rows,
        .out_rows = w.rows,
        .input = loaded.packed                ? GdnInput::kPacked
                 : l.ssm_qkv.has_descriptor() ? GdnInput::kGroup
                                              : GdnInput::kSeparate,
        .conv = loaded.convolve != nullptr,
        .half_padded = half,
        .plain_alpha = ab.row_format().has_value(),
        .fused_alpha = alpha_type && format_.fused_decode_kernels &&
                       ab.rows == 2 * c.ssm_num_v_heads,
        .tiled = loaded.project_tiled != nullptr,
        .q8 = storage.packed_rows &&
              hip::recurrent::ResidentDeltaShape(c.ssm_head_dim,
                                                 c.ssm_head_dim) &&
              w.cols == c.SsmValueDim() && UnpaddedQ8(c.SsmValueDim()),
        .decode_rotate =
            loaded.decode_slab.count && loaded.decode_slab.k == c.SsmValueDim(),
        .prefill_rotate = exl3_producer_rotation_ && w.is_full_descriptor() &&
                          output->k == c.SsmValueDim() &&
                          gufo::hip::Exl3PrefillSupported(*output),
        .side = SideBranchAvailable(),
        .q8_inputs =
            format_.stable_projections
                ? 0U
                : unsigned(ActivationStorage(l.ssm_qkv).packed_rows) |
                      (unsigned(ActivationStorage(l.ssm_gate).packed_rows)
                       << 1)};
    if (geometry.prefill_rotate)
      loaded.prefill_suh = output->suh;
    loaded.plans = &programs->shapes.try_emplace(geometry, geometry, kernels)
                        .first->second;
  }
  plans_.gdn = std::move(programs);
}

bool Executor::LinearAttention(
    const DeviceLayer& l, Session::LinearState& s, const float* x, float* out,
    std::uint32_t n_tokens, bool speculative, std::string* error_msg,
    bool projections_ready, bool project_output, GdnCheckpoint checkpoint,
    GdnChain chain, const std::uint16_t* mixed_rotated, ConvertedRows mixed) {
  const auto& layer = lora_pass_.plans->gdn->layers[LayerIndex(l)];
  auto* slab = exl3_dense_workspace_.input;
  const auto capacity = exl3_dense_workspace_.elements;
  const unsigned key =
      (prefill_phase ? kGdnPrefill : 0U) |
      (n_tokens > kVecBatch ? kGdnWide : 0U) |
      (n_tokens >= 1024 ? kGdnPadded : 0U) |
      (n_tokens <= scratch_rows_ ? kGdnFits : 0U) |
      (speculative ? kGdnVerify : 0U) | (projections_ready ? kGdnReady : 0U) |
      (project_output ? kGdnProject : 0U) |
      (slab && n_tokens <= scratch_rows_ &&
               std::uint64_t{n_tokens} * config().SsmValueDim() <= capacity
           ? kGdnRotationSpace
           : 0U) |
      layer.term_key;
  const auto& [recipe, launches] = (*layer.plans)[key];
  GdnRun run{*this,         l,        s,           layer,     recipe,     x,
             out,           n_tokens, speculative, error_msg, checkpoint, chain,
             mixed_rotated, slab,     mixed};
  return RunLayerPlan(launches, &run, error_msg);
}

bool Session::RecurrentChain::BeginWrite(const Session& session, unsigned count,
                                         GdnChainWords* words,
                                         std::string* error) {
  return Prepare(session, session.owner_->stream_, false, count, words, error);
}

void Session::RecurrentChain::Commit(unsigned count, bool provisional,
                                     const GdnChainWords& words) {
  const std::lock_guard lock(mutex);
  const auto first = (words.start + words.rows) % kGdnChainSlots;
  if (words.flush) {
    start = first;
    rows = 0;
  }
  rows += count;
  for (unsigned t = 0; t < count; ++t)
    round &= ~(1U << ((first + t) % kGdnChainSlots));
  round |= 1U << ((first + count - 1) % kGdnChainSlots);
  speculative = provisional;
}

bool Session::RecurrentChain::Export(const Session& session,
                                     std::string* error) {
  return Prepare(session, session.owner_->chain_stream_, true, 0, nullptr,
                 error);
}

bool Session::RecurrentChain::Prepare(const Session& session,
                                      hipStream_t stream, bool wait,
                                      unsigned count, GdnChainWords* words,
                                      std::string* error) {
  const std::lock_guard lock(mutex);
  if (broken) {
    AssignError(error,
                "a failed decode pass left the recurrent state inconsistent");
    return false;
  }
  if (words) {
    *words = {start, rows, rows + count > kGdnChainRows ? 1U : 0U, round};
    return true;
  }
  if (!rows)
    return true;
  if (speculative) {
    AssignError(error,
                "recurrent state read before its verification rolled back");
    return false;
  }
  const auto& c = session.owner_->config();
  if (!ApplyGdnChains(session.chain_layers_, session.state_format_, start, rows,
                      round, c.ssm_num_k_heads, c.ssm_num_v_heads, stream) ||
      !Check(hipGetLastError(), "recurrent chain", error) ||
      (wait &&
       !Check(hipStreamSynchronize(stream), "recurrent chain", error))) {
    broken = true;
    return false;
  }
  start = (start + rows) % kGdnChainSlots;
  rows = 0;
  round = 0;
  return true;
}

bool Executor::CommitGdnStates(Session& session, std::uint32_t keep,
                               std::uint32_t n, std::string* error_msg) {
#ifndef NDEBUG
  // Only unchained verifications commit, from materialized states.
  if (n > 1) {
    const std::lock_guard lock(session.chain_.mutex);
    assert(session.chain_.rows == 0);
  }
#endif
  if (n <= 1)
    return true;  // a one-token batch updates its state in place
  if (session.segmented_speculation_) {
    const auto lease = wide_lease_;
    if (lease.owner != &session || lease.epoch != session.mutation_epoch_ ||
        lease.rows.count != n) {
      AssignError(error_msg, "rollback outside the wide verification");
      return false;
    }
    wide_lease_ = {};
    return SegmentedRecurrent{*this, session, lease.rows, error_msg}.Retain(
        keep);
  }
  const Config& c = config();
  const bool conv = keep < n;
  const auto batch = session.GatherGdnLayers(
      stream_, error_msg, [&](auto& entry, std::size_t, const auto& l) {
        entry = {l.state, nullptr, l.state_snapshots, l.conv_state,
                 conv ? l.conv_snapshots.rows[keep - 1] : nullptr};
      });
  if (!batch)
    return false;
  RestoreGdnLayers(*batch, options_.recurrent_state, keep, n, c.ssm_num_k_heads,
                   c.ssm_num_v_heads, c.ConvHistoryElements(), stream_);
  return Check(hipGetLastError(), "state commit", error_msg);
}

bool Executor::SegmentedRecurrent::Retain(std::uint32_t keep) {
  const auto n = rows.count;
  if (keep == n)
    return true;
  auto& e = executor;
  const auto& c = e.config();
  const auto last = rows.segments() - 1;
  const auto [segment, local, whole] = rows.prefix(keep);
  const auto records = [&](std::uint32_t s, std::size_t il) -> RollbackRows {
    return s == 0 ? session.linear_[il].state_snapshots
                  : e.wide_segments_[s - 1].state[il];
  };
  // Whole kept segment: its end history is the next segment's start, or
  // the live history after the last one. Otherwise that segment's row.
  const auto conv_source = [&](std::size_t il) -> const float* {
    return whole ? (segment == last ? nullptr
                                    : e.wide_segments_[segment].conv_start[il])
                 : (segment == 0 ? session.linear_[il].conv_snapshots
                                 : e.wide_segments_[segment - 1].conv[il])
                       .rows[local - 1];
  };
  // The last segment has its own base. Earlier segments replay from the
  // pass base to preserve the original rounding boundaries.
  const std::uint32_t first = segment == last ? last : 0;
  const auto& from = segment == last ? e.wide_state_ : e.wide_base_;
  const std::size_t conv_elems = c.ConvHistoryElements();
  for (std::uint32_t s = first; s <= segment; ++s) {
    const std::uint32_t rows = s < segment ? this->rows.width : local;
    const auto batch = session.GatherGdnLayers(
        e.stream_, error, [&](auto& entry, std::size_t il, const auto& l) {
          entry = {l.state, s == first ? from[il] : nullptr, records(s, il),
                   l.conv_state, s == segment ? conv_source(il) : nullptr};
        });
    if (!batch)
      return false;
    RestoreGdnLayers(*batch, e.options_.recurrent_state, rows,
                     this->rows.rows(s), c.ssm_num_k_heads, c.ssm_num_v_heads,
                     conv_elems, e.stream_);
    if (!Check(hipGetLastError(), "wide state commit", error))
      return false;
  }
  if (session.ple_history_ != nullptr) {
    const float* ple =
        whole
            ? (segment == last ? nullptr : e.wide_segments_[segment].ple_start)
            : (segment == 0 ? session.ple_snapshots_
                            : e.wide_segments_[segment - 1].ple)
                  .rows[local - 1];
    if (ple != nullptr &&
        !Check(hipMemcpyAsync(
                   session.ple_history_, ple,
                   std::size_t{c.PleConvHistory()} * c.HcDim() * sizeof(float),
                   hipMemcpyDeviceToDevice, e.stream_),
               "wide PLE rollback", error))
      return false;
  }
  return true;
}

bool Executor::WideSlotFrame::RestoreAppend() {
  if (journal.written && session.kvarn_)
    session.kvarn_state_.Abort(session.spec_base_);
  return true;
}

bool Executor::WideSlotFrame::TransferRecurrent(bool restore) {
  if (restore && !journal.base)
    return true;
  auto& e = executor;
  const auto& c = e.config();
  const auto layers = session.GatherGdnLayers(
      e.stream_, error, [&](auto& entry, std::size_t il, const auto& l) {
        entry = restore ? GdnRestoreLayer{l.state,
                                          e.wide_base_[il],
                                          {},
                                          l.conv_state,
                                          e.wide_conv_base_[il]}
                        : GdnRestoreLayer{e.wide_base_[il],
                                          l.state,
                                          {},
                                          e.wide_conv_base_[il],
                                          l.conv_state};
      });
  if (!layers)
    return false;
  RestoreGdnLayers(*layers, e.options_.recurrent_state, 0, 1, c.ssm_num_k_heads,
                   c.ssm_num_v_heads, c.ConvHistoryElements(), e.stream_);
  return Check(hipGetLastError(), "wide recurrent base", error);
}

bool Executor::WideSlotFrame::TransferPle(bool restore) {
  if (!session.ple_history_ || (restore && !journal.base))
    return true;
  auto* live = session.ple_history_;
  auto* base = executor.wide_ple_base_;
  return Check(
      hipMemcpyAsync(restore ? live : base, restore ? base : live,
                     executor.config().PleHistoryElements() * sizeof(float),
                     hipMemcpyDeviceToDevice, executor.stream_),
      "wide PLE base", error);
}

bool Executor::WideSlotFrame::Recover() {
  auto& e = executor;
  if (!journal.armed) {
    const std::lock_guard lock(session.chain_.mutex);
    session.chain_.broken |= drain_status != hipSuccess;
    return !session.chain_.broken;
  }
  e.wide_lease_ = {};
  journal.clobbered |= drain_status != hipSuccess;
  return journal.Resolve(
      [&] {
        const bool restored =
            e.runtime_.programs().sequence.state_plan().Restore(this);
        if (!Check(hipStreamSynchronize(e.stream_), "wide state restore",
                   error) ||
            !restored)
          return false;
        session.ngram_ = ngram;
        session.spec_tokens_ = 0;
        return true;
      },
      [&] {
        const std::lock_guard lock(session.chain_.mutex);
        session.chain_.broken = true;
      });
}

}  // namespace gufo::models::qwen4exp::rocm
