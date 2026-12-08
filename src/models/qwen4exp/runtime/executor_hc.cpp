// Hyper-connection streams: the residual combine and the HC mix.

#include <map>

#include "src/families/decoder/residual.hpp"
#include "src/kernels/rocm/gemm/projection_ops.hpp"
#include "src/models/qwen4exp/runtime/executor_internal.hpp"

namespace decoder = gufo::families::decoder;
namespace gufo::models::qwen4exp::rocm {
namespace {
namespace residual = hip::residual;

struct MixKernels {
  decltype(&HcMixQ8Fused) fused;
  residual::WideMix<decltype(&HcDownF16Gemm), decltype(&HcMixF16Gemm)> wide;
  decltype(&W8A8Gemm) tiled;
  decltype(&HcDownSiluQ8_1) packed_down;
  decltype(&HcDownSiluF16) half_down;
  decltype(&SiluScaleQ8_1) packed_up;
  decltype(&HcUpF16Gemm) half_gate_up;
};
constexpr MixKernels kMixKernels{HcMixQ8Fused,  {HcDownF16Gemm, HcMixF16Gemm},
                                 W8A8Gemm,      HcDownSiluQ8_1,
                                 HcDownSiluF16, SiluScaleQ8_1,
                                 HcUpF16Gemm};
constexpr auto kMixEntries = residual::MixEntries(kMixKernels);
constexpr residual::MixRegistry<MixKernels> kMixRegistry(kMixEntries);

residual::MixMatrix MixMatrix(const DeviceTensor& tensor) {
  return {tensor.type, tensor.rows, tensor.cols, tensor.has_rows()};
}

template<class Member>
auto MixKernel(residual::MixStep step, residual::MixShape shape,
               Member member) {
  const auto* kernels = residual::ResolveMix(kMixRegistry, step, shape);
  return kernels ? kernels->*member : nullptr;
}
}  // namespace

struct Executor::CombinePrograms {
  using Cache = core::plan::PlanCache<decoder::CombineLayout>;
  struct Mixer {
    const float* gamma{};
    const float* inject{};
    const void* warm{};
    std::size_t warm_bytes{};
    decltype(&HcMixQ8Fused) fused{};
    const decltype(kMixKernels.wide)* wide{};
    decltype(&W8A8Gemm) tiled{}, tiled_copy{};
    decltype(&HcDownSiluQ8_1) packed_down{};
    decltype(&HcDownSiluF16) half_down{}, batch_half_down{};
    decltype(&SiluScaleQ8_1) packed_up{};
    decltype(&HcUpF16Gemm) half_gate_up{};
    bool full_norm{}, batch_packed_norm{};
  };
  std::map<const DeviceMixer*, Mixer> mixers;
  Cache cache;
  CombinePrograms(decoder::CombineGeometry geometry,
                  const core::plan::KernelTable& kernels)
      : cache(
            decoder::WideMixer * 2 - 1,
            [&](unsigned key) {
              geometry.wide = key & decoder::WideMixer;
              return decoder::SelectCombine(geometry, key);
            },
            [&](decoder::CombineLayout layout) {
              return decoder::BuildCombinePlan(layout, kernels);
            }) {}
};

struct Executor::CombineCall {
  Executor& e;
  const decoder::CombineLayout& plan;
  float* res;
  unsigned rows;
  AbliterationSite ablation;
  const DeviceMixer* next;
  const CombinePrograms::Mixer& mixer;
  MoeOutput moe;
  unsigned parts;
  DeferredResidual prior;
  std::string* error;
  const Config& c = e.config();
  const Scratch& s = e.s_;
  const float* gamma = mixer.gamma;
  HcNorm Outputs() const {
    using N = decoder::CombineNorm;
    HcNorm out{};
    out.f32 = plan.f32 ? s.xn : nullptr;
    out.scale = plan.scale ? s.xn_scale : nullptr;
    if (plan.defer)
      out.update = {s.block_out, s.hc_defer_w};
    if (plan.partials)
      out.inject_partials = s.inject;
    if (plan.norm == N::kWide || plan.norm == N::kTiled)
      out.converted.tiled = s.xn_q8t;
    if (plan.norm == N::kWide)
      out.converted.half = s.xn_half;
    if (plan.norm == N::kHalf)
      out.converted.half = static_cast<const __half*>(s.x_half);
    if (plan.norm == N::kDecode)
      out.converted.q8 = s.xn_q8_1;
    if (plan.norm == N::kMixer) {
      out.mixed.q8 = s.mixed_q8_1;
      out.mixed.inject_parts = mixer.inject ? HcInjectParts(c.hidden_size) : 1;
    }
    return out;
  }
  void settle_residual() {
    HcApplyDeferred(res, prior.block_out, prior.w, rows, c.hidden_size,
                    e.stream_);
    prior = {};
  }
  void sum_vector() {
    MoeEpilogue(s.down_e, s.weights, s.shexp_out, s.router + c.num_experts,
                c.num_experts + 1, s.block_out, rows, c.num_experts_used,
                c.hidden_size, e.stream_);
  }
  void sum_half() {
    MoeEpilogueVec4F16(reinterpret_cast<const __half*>(s.down_e), s.weights,
                       s.shexp_out, s.router + c.num_experts, c.num_experts + 1,
                       s.block_out, rows, c.num_experts_used, c.hidden_size,
                       e.stream_);
  }
  void sum_exl3() {
    Exl3PrefillCombine(*moe.layer, e.Exl3PrefillView(), s.ids, rows,
                       c.num_experts_used, s.weights, s.shexp_out,
                       s.router + c.num_experts, c.num_experts + 1, s.block_out,
                       e.stream_);
  }
  void ablate() { e.ProjectAbliteration(s.block_out, rows, ablation); }
  bool next_mixer();
  bool decode() {
    return HcCombineQ8_1(res, s.block_out, s.inject, parts, gamma, s.xn,
                         s.xn_q8_1, rows, c.hidden_size, c.hc_count, c.rms_eps,
                         e.stream_);
  }
  bool wide() {
    const float* fused_inject = plan.partials ? mixer.inject : nullptr;
    return HcCombineF16(res, s.block_out, s.inject, parts, gamma, s.xn_half,
                        s.xn_q8t, rows, c.hidden_size, c.hc_count, c.rms_eps,
                        e.stream_, plan.defer ? s.hc_defer_w : nullptr,
                        s.inject, fused_inject) == plan.defer;
  }
  bool moe_half() {
    const float* fused_inject = plan.partials ? mixer.inject : nullptr;
    return HcCombineMoeF16(
        res, reinterpret_cast<const __half*>(s.down_e), s.weights, s.shexp_out,
        s.router + c.num_experts, c.num_experts + 1, c.num_experts_used,
        s.inject, parts, gamma, s.xn_half, s.xn_q8t, rows, c.hidden_size,
        c.hc_count, c.rms_eps, e.stream_, prior.block_out, prior.w, s.inject,
        fused_inject,
        plan.norm == decoder::CombineNorm::kFloat && gamma ? s.xn : nullptr);
  }
  bool combine() {
    Exl3PrefillMoeRows expert{};
    if (plan.fused) {
      const auto& down = moe.layer->ffn_down_exps;
      const auto scratch = e.Exl3PrefillView();
      expert = {down.device_exl3,
                s.ids,
                scratch.inverse,
                scratch.out,
                s.weights,
                s.shexp_out,
                s.router + c.num_experts,
                c.num_experts + 1,
                c.num_experts_used,
                down.rows};
    }
    const bool half = plan.norm == decoder::CombineNorm::kHalf;
    const bool tiled = plan.norm == decoder::CombineNorm::kTiled;
    float* scale = plan.scale ? s.xn_scale : nullptr;
    return HcCombine(res, s.block_out, s.inject, parts, gamma, s.xn, rows,
                     c.hidden_size, c.hc_count, c.rms_eps, e.stream_,
                     e.format_.fixed_width_prefill && !prefill_phase,
                     e.format_.fixed_width_prefill && prefill_phase,
                     half ? static_cast<__half*>(s.x_half) : nullptr, scale,
                     plan.fused ? &expert : nullptr, tiled ? s.xn_q8t : nullptr,
                     plan.defer ? s.hc_defer_w : nullptr,
                     prior) == (half || tiled);
  }
};

bool Executor::CombineCall::next_mixer() {
  const auto& m = *next;
  // The combine, both projections, SiLU and the epilogue in one launch, with
  // the outputs and producer-written Q8_1 rows of the separate kernels.
  HcFusedMix mix{
      e.DecodeMixerDown(m).data,
      m.up.data,
      res,
      s.block_out,
      s.inject,
      parts,
      gamma,
      s.xn,
      s.xn_q8_1,
      s.lo,
      s.lo_q8_1,
      static_cast<std::uint32_t>(::gufo::hip::ggml::PackedRowsBytes(
                                     1, static_cast<int>(c.hc_low_rank)) /
                                 36 * 32),
      mixer.inject,
      s.mixed,
      s.mixed_q8_1,
      mixer.inject ? s.inject : nullptr,
      c.hidden_size,
      c.hc_count,
      c.hc_low_rank,
      c.rms_eps,
      1.0F / static_cast<float>(c.hc_count)};
  mix.next = mixer.warm;
  mix.next_bytes = mixer.warm_bytes;
  if (plan.fused) {
    mix.moe_out = s.down_e;
    mix.moe_weights = s.weights;
    mix.moe_shared = s.shexp_out;
    mix.moe_gate = s.router + c.num_experts;
    mix.moe_gate_stride = c.num_experts + 1;
    mix.moe_k = c.num_experts_used;
    mix.moe_block_out = s.block_out;
  }
  if (!mixer.fused(e.hc_fused_state_, mix, rows, e.stream_))
    return false;
  return m.inject.empty() || mixer.inject ||
         e.Dense({e.stream_, e.exl3_, nullptr, {.q8 = s.xn_q8_1}}, m.inject,
                 s.xn, s.inject, rows, error);
}

void Executor::PrepareCombinePlans() {
  using C = CombineCall;
  using core::plan::FamilyKernel;
  const core::plan::KernelTable kernels{
      {"sum_half", FamilyKernel<&C::sum_half>},
      {"sum_vector", FamilyKernel<&C::sum_vector>},
      {"sum_exl3", FamilyKernel<&C::sum_exl3>},
      {"ablate", FamilyKernel<&C::ablate>},
      {"settle_residual", FamilyKernel<&C::settle_residual>},
      {"hc_moe_half", FamilyKernel<&C::moe_half>},
      {"next_mixer", FamilyKernel<&C::next_mixer>},
      {"hc_wide", FamilyKernel<&C::wide>},
      {"hc_q8", FamilyKernel<&C::decode>},
      {"hc", FamilyKernel<&C::combine>}};
  const auto& c = config();
  auto plans = std::make_shared<CombinePrograms>(
      decoder::CombineGeometry{
          false, route::HcFourLaneCombine(c.hc_count, c.hidden_size),
          route::HcHalfExpertCombine(c.hc_count, c.hidden_size),
          format_.fixed_width_prefill, hc_down_q8_,
          UnpaddedQ8(c.HcDim()) && c.hidden_size % 32 == 0},
      kernels);
  auto add = [&](const DeviceMixer& m, const DeviceTensor& warm) {
    auto& binding = plans->mixers[&m];
    binding.gamma = m.norm.f32();
    binding.inject = residual::MixReadsFloatInject(MixMatrix(m.inject))
                         ? m.inject.f32()
                         : nullptr;
    const residual::MixShape shape{c.hc_count, c.hidden_size, c.hc_low_rank,
                                   MixMatrix(m.down), MixMatrix(m.up)};
    auto copy = shape;
    copy.down = MixMatrix(m.down_q8);
    using S = residual::MixStep;
    binding.batch_packed_norm =
        ActivationStorage(DecodeMixerDown(m)).packed_rows;
    binding.tiled = MixKernel(S::kTiledDown, shape, &MixKernels::tiled);
    binding.tiled_copy = MixKernel(S::kTiledDown, copy, &MixKernels::tiled);
    binding.full_norm = (!m.inject.empty() && !binding.inject) ||
                        (hc_down_q8_ && !binding.tiled_copy);
    if (const auto* kernels =
            residual::ResolveMix(kMixRegistry, S::kWide, shape))
      binding.wide = &kernels->wide;
    binding.packed_up = MixKernel(S::kPackedUp, shape, &MixKernels::packed_up);
    binding.half_gate_up =
        MixKernel(S::kHalfGateUp, shape, &MixKernels::half_gate_up);
    if (format_.decode_mixer_copies) {
      binding.packed_down =
          MixKernel(S::kPackedDown, copy, &MixKernels::packed_down);
      binding.half_down =
          MixKernel(S::kHalfDown, shape, &MixKernels::half_down);
      binding.batch_half_down =
          MixKernel(S::kBatchHalfDown, shape, &MixKernels::half_down);
    }
    // The fused decode mixer reads the pair a decode pass reads (HcMix):
    // the Q8_0 down copy where the format keeps one.
    auto decode = shape;
    decode.down = MixMatrix(DecodeMixerDown(m));
    if (hc_fused_state_)
      binding.fused = MixKernel(S::kFused, decode, &MixKernels::fused);
    if (!warm.empty() &&
        reinterpret_cast<std::uintptr_t>(warm.data) % 16 == 0) {
      binding.warm = warm.data;
      binding.warm_bytes = std::min(kMixNextBytes, WeightBytes(warm)) / 16 * 16;
    }
  };
  for (const auto& l : model_->layers()) {
    add(l.hc_attn, l.linear ? (l.ssm_in.empty() ? l.ssm_qkv : l.ssm_in)
                            : (l.attn_qkv.empty() ? l.attn_q : l.attn_qkv));
    add(l.hc_ffn, l.router);
  }
  add(model_->hc_head(), {});
  if (model_->has_mtp()) {
    const auto& mtp = model_->mtp();
    add(mtp.hc_attn, {});
    add(mtp.hc_ffn, mtp.router);
    add(mtp.nextn_head, {});
  }
  wide_mixer_ = std::ranges::any_of(model_->layers(), [&](const auto& layer) {
    return plans->mixers.at(&layer.hc_attn).tiled ||
           plans->mixers.at(&layer.hc_ffn).tiled;
  });
  combine_plans_ = std::move(plans);
}

bool Executor::BatchMixerPackedNorm(const DeviceMixer& mixer) const {
  return combine_plans_->mixers.at(&mixer).batch_packed_norm;
}

bool Executor::WideMixer(const DeviceMixer* next) const {
  const auto& c = config();
  return residual::HcWideMixerGeometry(c.hc_count, c.hidden_size) &&
         (next ? bool(combine_plans_->mixers.at(next).tiled) : wide_mixer_);
}

bool Executor::FusedMixer(const DeviceMixer& m, unsigned rows) const {
  return !MatrixRows(rows) && rows && combine_plans_->mixers.at(&m).fused;
}

bool Executor::Combine(HcNorm& output, std::string* error, float* res,
                       unsigned parts, const DeviceMixer* next, unsigned rows,
                       bool defer_res, AbliterationSite ablation, bool adjacent,
                       MoeOutput moe, HcNorm input) {
  const auto& c = config();
  static constexpr CombinePrograms::Mixer no_mixer{};
  const auto& mixer = next ? combine_plans_->mixers.at(next) : no_mixer;
  const bool half_prior = input.update.w && !input.scale;
  const unsigned key =
      unsigned(moe.kind) | bool(mixer.gamma) * decoder::Norm |
      MatrixRows(rows) * decoder::Matrix | prefill_phase * decoder::Prompt |
      (rows <= scratch_rows_ && c.HcDim() <= half_input_cols_) *
          decoder::FitsNorm |
      ablation.on() * decoder::Ablate |
      (adjacent && mixer.fused && !MatrixRows(rows)) * decoder::NextMixer |
      defer_res * decoder::DeferResidual | half_prior * decoder::HalfResidual |
      bool(input.update.w && input.scale) * decoder::PriorResidual |
      (mixer.inject && rows >= 96 &&
       parts == HcInjectPartsVec4(c.hidden_size)) *
          decoder::InjectPartials |
      mixer.full_norm * decoder::FullNorm |
      WideMixer(next) * decoder::WideMixer;
  const auto& program = combine_plans_->cache[key];
  CombineCall call{*this,    program.layout, res,   rows,
                   ablation, next,           mixer, moe,
                   parts,    input.update,   error};
  if (!RunLayerPlan(program.launches, &call, error)) {
    if (error && error->empty())
      *error = "bound HC combine rejected its operands";
    return false;
  }
  output = call.Outputs();
  return true;
}

bool Executor::HcMix(const DeviceMixer& m, const float* res, float* mixed,
                     float* inject, std::uint32_t n_tokens,
                     std::string* error_msg, bool half_only, bool no_f32,
                     std::span<const DeviceTensor* const> rotate_for,
                     const std::uint16_t** rotated, HcNorm norm,
                     HcMixed* mixed_rows) {
  const Config& c = config();
  if (mixed_rows)
    *mixed_rows = {};
  auto xn_input = norm.converted;
  const bool wide_norm = xn_input.half && xn_input.tiled;
  if (rotated)
    *rotated = nullptr;
  if (norm.mixed.q8) {
    if (mixed_rows)
      *mixed_rows = norm.mixed;
    return true;
  }
  const auto& mixer = combine_plans_->mixers.at(&m);
  const bool q8_down = !wide_norm && xn_input.tiled && mixer.tiled_copy;
  if (!norm.f32 && !xn_input.half && !xn_input.tiled) {
    void* tiled =
        MatrixRows(n_tokens) && n_tokens <= scratch_rows_ &&
                n_tokens % hip::kQ8ActTileTokens == 0 && mixer.tiled &&
                !xn_input.q8 && !DenseF16Route(m.down, n_tokens) &&
                hip::IsFusedRMSNormQuantizeQ8_1Supported(c.hidden_size)
            ? s_.xn_q8t
            : nullptr;
    RmsNormRows(res, m.norm.f32(), s_.xn, n_tokens, c.HcDim(), c.hc_count,
                c.rms_eps, stream_, tiled);
    xn_input.tiled = tiled;
  }
  const float* xn = norm.f32 ? norm.f32 : s_.xn;
  const bool extras =
      n_tokens <= scratch_rows_ && c.hidden_size <= model_->max_half_cols();
  const bool fused_projection =
      wide_norm && n_tokens >= 96 && extras && mixer.wide;
  const bool q8_decode_down = !q8_down && format_.decode_mixer_copies &&
                              !wide_norm && !MatrixRows(n_tokens) &&
                              !m.down_q8.empty();
  const bool q8_decode_silu =
      q8_decode_down && n_tokens <= kHcDecodeMaxRows && mixer.packed_down;
  const bool fused_down = !q8_down && !q8_decode_down && !wide_norm &&
                          !MatrixRows(n_tokens) && mixer.half_down;
  const bool half_gate = !fused_projection && format_.fixed_width_prefill &&
                         prefill_phase && !wide_norm && extras &&
                         mixer.half_gate_up && DenseF16Route(m.up, n_tokens) &&
                         m.up.cols <= half_input_cols_;
  if (fused_projection) {
    // The up projection writes x_half; keep its input in the gate buffer.
    if (!mixer.wide->down(m.down.data, xn_input.tiled,
                          reinterpret_cast<__half*>(s_.hc_gate), n_tokens,
                          stream_, m.down.rows, m.down.cols)) {
      AssignError(error_msg, "fused HC down projection failed");
      return false;
    }
  } else {
    if (wide_norm || q8_down) {
      const DeviceTensor& down = q8_down ? m.down_q8 : m.down;
      const auto project = q8_down ? mixer.tiled_copy : mixer.tiled;
      if (!project || !project(down.data, xn_input.tiled, s_.lo, n_tokens,
                               down.rows, down.cols, stream_)) {
        AssignError(error_msg, "tiled HC down projection failed");
        return false;
      }
    } else if (q8_decode_silu) {
      Q8Input q;
      if (!Quantize(stream_, xn, n_tokens, m.down_q8.cols, &q, error_msg,
                    xn_input.q8))
        return false;
      if (!mixer.packed_down(m.down_q8.data, q.data, s_.lo,
                             1.0F / static_cast<float>(c.hc_count), n_tokens,
                             static_cast<std::uint32_t>(
                                 ::gufo::hip::ggml::PackedRowsBytes(
                                     1, static_cast<int>(c.hc_low_rank)) /
                                 36 * 32),
                             s_.lo_q8_1, stream_, m.down_q8.cols,
                             m.down_q8.rows)) {
        AssignError(error_msg, "fused HC down projection failed");
        return false;
      }
    } else if (q8_decode_down) {
      if (!Dense({stream_, exl3_, nullptr, xn_input}, m.down_q8, xn, s_.lo,
                 n_tokens, error_msg))
        return false;
    } else if (fused_down) {
      mixer.half_down(m.down.data, xn, s_.lo, n_tokens, stream_, m.down.rows,
                      m.down.cols);
    } else if (!Dense({stream_, exl3_, nullptr, xn_input}, m.down, xn, s_.lo,
                      n_tokens, error_msg)) {
      return false;
    }
    const float scale = 1.0F / static_cast<float>(c.hc_count);
    const std::uint32_t lo_q8_cols = static_cast<std::uint32_t>(
        ::gufo::hip::ggml::PackedRowsBytes(1, static_cast<int>(c.hc_low_rank)) /
        36 * 32);
    if (q8_decode_silu ||
        (!MatrixRows(n_tokens) && mixer.packed_up &&
         mixer.packed_up(s_.lo, scale, n_tokens, c.hc_low_rank, lo_q8_cols,
                         s_.lo_q8_1, stream_))) {
      const Q8Input lo{s_.lo, s_.lo_q8_1, n_tokens, c.hc_low_rank};
      if (!Dense({stream_, exl3_}, m.up, lo, s_.hc_gate, error_msg)) {
        return false;
      }
    } else {
      if (!fused_down)
        SiluScale(s_.lo, scale,
                  static_cast<std::size_t>(n_tokens) * c.hc_low_rank, stream_);
      if (half_gate) {
        if (diagnostics_active_)
          cycle_diagnostics_.prefill_plain_rows += n_tokens;
        PrepareHalfInput(stream_, s_.lo, n_tokens, m.up.cols);
        if (!mixer.half_gate_up(m.up.data,
                                static_cast<const __half*>(s_.x_half),
                                reinterpret_cast<__half*>(s_.hc_gate), n_tokens,
                                m.up.rows, m.up.cols, stream_)) {
          AssignError(error_msg, "HC up F16 GEMM failed");
          return false;
        }
      } else if (!Dense({stream_, exl3_}, m.up, s_.lo, s_.hc_gate, n_tokens,
                        error_msg)) {
        return false;
      }
    }
  }
  const bool fused_inject = inject != nullptr && mixer.inject;
  // The previous combine already wrote these partials from the same norm.
  const bool inject_done = norm.inject_partials != nullptr;
  // A separate inject projection can overwrite the half workspace. Keep
  // the full mixed row available for the following projection in that case.
  half_only =
      half_only && (inject == nullptr || m.inject.empty() || fused_inject);
  const bool vectorized =
      wide_norm || (MatrixRows(n_tokens) &&
                    route::HcVec4Epilogue(c.hc_count, c.hidden_size));
  // The wide mixer also writes the F16 and tiled Q8 operands of the
  // projections that follow.
  if (wide_norm) {
    if (fused_projection) {
      if (!mixer.wide->up(
              m.up.data, reinterpret_cast<const __half*>(s_.hc_gate),
              xn_input.half,
              fused_inject && !inject_done ? mixer.inject : nullptr,
              half_only || no_f32 ? nullptr : mixed,
              static_cast<__half*>(s_.x_half), half_only ? nullptr : s_.x_q8t,
              inject, n_tokens, c.hidden_size, c.hc_low_rank, stream_)) {
        AssignError(error_msg, "fused HC projection failed");
        return false;
      }
    } else {
      HcMixEpilogueVec4F16(xn_input.half, s_.hc_gate,
                           fused_inject ? mixer.inject : nullptr, mixed,
                           extras ? static_cast<__half*>(s_.x_half) : nullptr,
                           extras ? s_.x_q8t : nullptr, inject, n_tokens,
                           c.hidden_size, stream_);
    }
    if (extras && mixed_rows) {
      mixed_rows->half = static_cast<const __half*>(s_.x_half);
      if (!half_only || !fused_projection) {
        mixed_rows->tiled = s_.x_q8t;
      }
    }
  } else if (vectorized) {
    // EXL3 prefill: the plain F16 projections of `mixed` (router, alpha/beta)
    // read these F16 rows instead of a separate narrowing pass.
    auto* mixed_half = format_.fixed_width_prefill && prefill_phase && extras &&
                               c.hidden_size <= half_input_cols_
                           ? static_cast<__half*>(s_.x_half)
                           : nullptr;
    bool half_written = mixed_half != nullptr;
    const auto* gate_half =
        half_gate ? reinterpret_cast<const __half*>(s_.hc_gate) : nullptr;
    if (norm.scale)
      HcMixEpilogueVec4FromRes(res, m.norm.f32(), norm.scale, s_.hc_gate,
                               fused_inject ? mixer.inject : nullptr, mixed,
                               inject, n_tokens, c.hidden_size, stream_,
                               mixed_half, gate_half, norm.update);
    else
      half_written = HcMixEpilogueVec4(
          xn, s_.hc_gate, fused_inject ? mixer.inject : nullptr, mixed, inject,
          n_tokens, c.hidden_size, c.hc_count, stream_, mixed_half, gate_half);
    if (half_written && mixed_rows)
      mixed_rows->half = mixed_half;
  } else {
    // A decode batch's projections of `mixed` share its Q8_1 rows, which
    // the epilogue writes as it stores them.
    const bool q8 = !MatrixRows(n_tokens) && UnpaddedQ8(c.hidden_size);
    // EXL3 decode: the epilogue also rotates mixed for the projections that
    // read it next (GDN qkv/z, attention q/k/v or the shared MLP), removing
    // their separate rotation launch; the same rounded FP16 values.
    const auto slabs =
        rotated ? Exl3Slabs(rotate_for, n_tokens) : Exl3InputSlabs{};
    const bool rotation_written =
        HcMixEpilogue(xn, s_.hc_gate, fused_inject ? mixer.inject : nullptr,
                      mixed, inject, n_tokens, c.hidden_size, c.hc_count,
                      stream_, q8 ? s_.mixed_q8_1 : nullptr, slabs);
    if (rotated && rotation_written)
      *rotated = slabs.out;
    if (q8 && mixed_rows)
      mixed_rows->q8 = s_.mixed_q8_1;
  }
  if (mixed_rows)
    mixed_rows->inject_parts =
        fused_inject ? (vectorized ? HcInjectPartsVec4(c.hidden_size)
                                   : HcInjectParts(c.hidden_size))
                     : 1;
  if (inject != nullptr && !m.inject.empty() && !fused_inject) {
    // A quantized inject projection (the draft block's) reads an F32 norm;
    // on the wide route the combine only produced F16, so norm again.
    if (wide_norm) {
      xn_input = {};
      RmsNormRows(res, m.norm.f32(), s_.xn, n_tokens, c.HcDim(), c.hc_count,
                  c.rms_eps, stream_);
    }
    // The separate inject may use the shared conversion workspace. Its xn
    // half copy may already have been consumed by the mixer up projection.
    if (mixed_rows) {
      mixed_rows->half = nullptr;
      mixed_rows->tiled = nullptr;
    }
    if (!Dense({stream_, exl3_, nullptr, {.q8 = xn_input.q8}}, m.inject, xn,
               inject, n_tokens, error_msg)) {
      return false;
    }
  }
  return true;
}

bool Executor::HcMixBatch(const DeviceMixer& m, const float* res, bool normed,
                          float* mixed, float* inject, std::uint32_t rows,
                          std::string* error, ConvertedRows xn,
                          HcMixed* mixed_rows) {
  const auto& c = config();
  if (mixed_rows)
    *mixed_rows = {};
  if (!normed) {
    xn = {};
    RmsNormRows(res, m.norm.f32(), s_.xn, rows, c.HcDim(), c.hc_count,
                c.rms_eps, stream_);
  }
  // The epilogues below also write the Q8_1 rows the following Q8_0
  // projections read, byte-identical to ::gufo::hip::ggml::PackRows: the HC up
  // projection's whenever it is Q8_0 (GGUF, and EXL3's q8/calibrated
  // mixers, as HcMix does), mixed's for GGUF only (an EXL3 model's
  // projections of mixed read FP32 or rotated rows).
  const auto q8t_fits = [&](std::uint32_t cols) {
    const auto padded = (rows + kDecodeRows - 1) / kDecodeRows * kDecodeRows;
    return ::gufo::hip::ggml::PackedRowsBytes(padded, static_cast<int>(cols)) <=
           Q8TiledBytes(scratch_rows_, model_->max_q8_cols());
  };
  const auto& mixer = combine_plans_->mixers.at(&m);
  const bool q8_down = format_.decode_mixer_copies && !m.down_q8.empty();
  const float scale = 1.0F / static_cast<float>(c.hc_count);
  bool up_done = false;
  if (mixer.batch_half_down && !q8_down) {
    mixer.batch_half_down(m.down.data, s_.xn, s_.lo, rows, stream_, m.down.rows,
                          m.down.cols);
  } else {
    if (!DenseBatch(q8_down ? m.down_q8 : m.down, s_.xn, s_.lo, rows, error,
                    xn))
      return false;
    const std::uint32_t lo_q8_cols = static_cast<std::uint32_t>(
        ::gufo::hip::ggml::PackedRowsBytes(1, static_cast<int>(c.hc_low_rank)) /
        36 * 32);
    if (mixer.packed_up) {
      if (rows <= kDecodeRows &&
          mixer.packed_up(s_.lo, scale, rows, c.hc_low_rank, lo_q8_cols,
                          s_.lo_q8_1, stream_)) {
        if (!Dense({stream_, exl3_}, m.up,
                   Q8Input{s_.lo, s_.lo_q8_1, rows, c.hc_low_rank}, s_.hc_gate,
                   error))
          return false;
        up_done = true;
      } else if (rows > kDecodeRows && q8t_fits(c.hc_low_rank) &&
                 mixer.packed_up(s_.lo, scale, rows, c.hc_low_rank, lo_q8_cols,
                                 s_.x_q8t, stream_)) {
        if (!DenseBatch(m.up, s_.lo, s_.hc_gate, rows, error, {.q8 = s_.x_q8t}))
          return false;
        up_done = true;
      }
    }
    if (!up_done)
      SiluScale(s_.lo, scale, std::size_t{rows} * c.hc_low_rank, stream_);
  }
  if (!up_done && !DenseBatch(m.up, s_.lo, s_.hc_gate, rows, error))
    return false;
  const bool fused_inject = inject != nullptr && mixer.inject;
  const bool separate_inject =
      inject != nullptr && !m.inject.empty() && !fused_inject;
  // Keep each row's scalar epilogue/reduction independently of the total
  // row count, including prompt replay and concatenated decode batches.
  // A separate inject projection requantizes xn into x_q8t, so wide rows
  // then leave mixed to its consumers' own quantization.
  void* mixed_q8 = nullptr;
  if (format_.batch_q8_rows && UnpaddedQ8(c.hidden_size)) {
    if (rows <= kDecodeRows)
      mixed_q8 = s_.mixed_q8_1;
    else if (!separate_inject && q8t_fits(c.hidden_size))
      mixed_q8 = s_.x_q8t;
  }
  HcMixEpilogue(s_.xn, s_.hc_gate, fused_inject ? mixer.inject : nullptr, mixed,
                inject, rows, c.hidden_size, c.hc_count, stream_, mixed_q8);
  if (mixed_rows)
    mixed_rows->q8 = mixed_q8;
  if (mixed_rows)
    mixed_rows->inject_parts = fused_inject ? HcInjectParts(c.hidden_size) : 1;
  if (separate_inject) {
    // Wide decode reuses the norm buffer for the up projection; narrow
    // decode keeps it in a dedicated Q8 row slot.
    if (!DenseBatch(m.inject, s_.xn, inject, rows, error,
                    rows <= kDecodeRows ? xn : ConvertedRows{}))
      return false;
  }
  return true;
}

}  // namespace gufo::models::qwen4exp::rocm
