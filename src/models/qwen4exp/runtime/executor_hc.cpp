// Hyper-connection streams: the residual combine and the HC mix.

#include <map>

#include "src/models/qwen4exp/runtime/combine_plan.hpp"
#include "src/models/qwen4exp/runtime/executor_internal.hpp"

namespace gufo::models::qwen4exp::rocm {

struct Executor::CombinePrograms {
  using Cache = core::plan::PlanCache<route::CombineLayout>;
  struct Mixer {
    const float* gamma{};
    const float* inject{};
    const void* warm{};
    std::size_t warm_bytes{};
    bool fused{}, full_norm{};
  };
  std::map<const DeviceMixer*, Mixer> mixers;
  Cache cache;
  CombinePrograms(route::CombineGeometry geometry,
                  const core::plan::KernelTable& kernels)
      : cache(
            route::FullNorm * 2 - 1,
            [&](unsigned key) { return route::SelectCombine(geometry, key); },
            [&](route::CombineLayout layout) {
              return route::BuildCombinePlan(layout, kernels);
            }) {}
};

struct Executor::CombineCall {
  Executor& e;
  const route::CombineLayout& plan;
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
    using N = route::CombineNorm;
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
  bool settle_residual() {
    HcApplyDeferred(res, prior.block_out, prior.w, rows, c.hidden_size,
                    e.stream_);
    prior = {};
    return true;
  }
  bool sum_vector() {
    MoeEpilogue(s.down_e, s.weights, s.shexp_out, s.router + c.num_experts,
                c.num_experts + 1, s.block_out, rows, c.num_experts_used,
                c.hidden_size, e.stream_);
    return true;
  }
  bool sum_half() {
    MoeEpilogueVec4F16(reinterpret_cast<const __half*>(s.down_e), s.weights,
                       s.shexp_out, s.router + c.num_experts, c.num_experts + 1,
                       s.block_out, rows, c.num_experts_used, c.hidden_size,
                       e.stream_);
    return true;
  }
  bool sum_exl3() {
    Exl3PrefillCombine(*moe.layer, e.Exl3PrefillView(), s.ids, rows,
                       c.num_experts_used, s.weights, s.shexp_out,
                       s.router + c.num_experts, c.num_experts + 1, s.block_out,
                       e.stream_);
    return true;
  }
  bool ablate() {
    e.ProjectAbliteration(s.block_out, rows, ablation);
    return true;
  }
  template<auto LaunchMixer>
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
    return HcCombineMoeF16(res, reinterpret_cast<const __half*>(s.down_e),
                           s.weights, s.shexp_out, s.router + c.num_experts,
                           c.num_experts + 1, c.num_experts_used, s.inject,
                           parts, gamma, s.xn_half, s.xn_q8t, rows,
                           c.hidden_size, c.hc_count, c.rms_eps, e.stream_,
                           prior.block_out, prior.w, s.inject, fused_inject);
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
    const bool half = plan.norm == route::CombineNorm::kHalf;
    const bool tiled = plan.norm == route::CombineNorm::kTiled;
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

template<auto LaunchMixer>
bool Executor::CombineCall::next_mixer() {
  const auto& m = *next;
  const bool fused_inject = mixer.inject != nullptr;
  // The combine, both projections, SiLU and the epilogue in one launch, with
  // the outputs and producer-written Q8_1 rows of the separate kernels.
  HcFusedMix mix{
      m.down.data,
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
      static_cast<std::uint32_t>(
          qfn_mmq_q8_1_bytes(1, static_cast<int>(c.hc_low_rank)) / 36 * 32),
      fused_inject ? m.inject.f32() : nullptr,
      s.mixed,
      s.mixed_q8_1,
      fused_inject ? s.inject : nullptr,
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
  if (!LaunchMixer(e.hc_fused_state_, mix, rows, e.stream_))
    return false;
  return m.inject.empty() || fused_inject ||
         e.Dense({e.stream_, e.exl3_, nullptr, {.q8 = s.xn_q8_1}}, m.inject,
                 s.xn, s.inject, rows, error);
}

void Executor::PrepareCombinePlans() {
  using C = CombineCall;
  using core::plan::FamilyKernel;
  const core::plan::KernelTable kernels{
      {"sum_half", FamilyKernel<C, &C::sum_half>},
      {"sum_vector", FamilyKernel<C, &C::sum_vector>},
      {"sum_exl3", FamilyKernel<C, &C::sum_exl3>},
      {"ablate", FamilyKernel<C, &C::ablate>},
      {"settle_residual", FamilyKernel<C, &C::settle_residual>},
      {"hc_moe_half", FamilyKernel<C, &C::moe_half>},
      {"next_mixer",
       routes_.fused_hc_mixer == route::FusedHcMixerKernel::kHidden2048Rank256
           ? FamilyKernel<C, &C::next_mixer<HcMixQ8FusedQwen4>>
           : FamilyKernel<C, &C::next_mixer<HcMixQ8Fused>>},
      {"hc_wide", FamilyKernel<C, &C::wide>},
      {"hc_q8", FamilyKernel<C, &C::decode>},
      {"hc", FamilyKernel<C, &C::combine>}};
  const auto& c = config();
  auto plans = std::make_shared<CombinePrograms>(
      route::CombineGeometry{
          wide_mixer_, route::HcFourLaneCombine(c.hc_count, c.hidden_size),
          route::HcHalfExpertCombine(c.hc_count, c.hidden_size),
          format_.fixed_width_prefill, hc_down_q8_,
          UnpaddedQ8(c.HcDim()) && c.hidden_size % 32 == 0},
      kernels);
  auto add = [&](const DeviceMixer& m, const DeviceTensor& warm) {
    auto& binding = plans->mixers[&m];
    binding.gamma = m.norm.f32();
    binding.inject = InjectWeights(m);
    binding.full_norm = (!m.inject.empty() && !binding.inject) ||
                        (hc_down_q8_ && m.down_q8.empty());
    if (!warm.empty() &&
        reinterpret_cast<std::uintptr_t>(warm.data) % 16 == 0) {
      binding.warm = warm.data;
      binding.warm_bytes = std::min(kMixNextBytes, WeightBytes(warm)) / 16 * 16;
    }
    binding.fused =
        hc_fused_state_ && format_.fused_decode_kernels &&
        routes_.fused_hc_mixer != route::FusedHcMixerKernel::kNone &&
        UnpaddedQ8(c.HcDim()) && UnpaddedQ8(c.hidden_size) && !m.down.exl3 &&
        m.down.type == GgmlType::kQ8_0 && m.down.rows == c.hc_low_rank &&
        m.down.cols == c.HcDim() && !m.up.exl3 &&
        m.up.type == GgmlType::kQ8_0 && m.up.rows == c.HcDim() &&
        m.up.cols == c.hc_low_rank;
  };
  for (const auto& l : model_->layers()) {
    add(l.hc_attn, l.linear ? (l.ssm_in.empty() ? l.ssm_qkv : l.ssm_in)
                            : (l.attn_qkv.empty() ? l.attn_q : l.attn_qkv));
    add(l.hc_ffn, l.router);
  }
  if (model_->has_mtp())
    add(model_->mtp().hc_ffn, model_->mtp().router);
  combine_plans_ = std::move(plans);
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
      unsigned(moe.kind) | bool(mixer.gamma) * route::Norm |
      MatrixRows(rows) * route::Matrix | prefill_phase * route::Prompt |
      (rows <= scratch_rows_ && c.HcDim() <= half_input_cols_) *
          route::FitsNorm |
      ablation.on() * route::Ablate |
      (adjacent && mixer.fused && !MatrixRows(rows)) * route::NextMixer |
      defer_res * route::DeferResidual | half_prior * route::HalfResidual |
      bool(input.update.w && input.scale) * route::PriorResidual |
      (mixer.inject && rows >= 96 &&
       parts == HcInjectPartsVec4(c.hidden_size)) *
          route::InjectPartials |
      mixer.full_norm * route::FullNorm;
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
  const bool q8_down = !wide_norm && xn_input.tiled && !m.down_q8.empty();
  if (!norm.f32 && !xn_input.half && !xn_input.tiled) {
    RmsNormRows(res, m.norm.f32(), s_.xn, n_tokens, c.HcDim(), c.hc_count,
                c.rms_eps, stream_);
  }
  const float* xn = norm.f32 ? norm.f32 : s_.xn;
  const bool extras =
      n_tokens <= scratch_rows_ && c.hidden_size <= model_->max_half_cols();
  const bool fused_projection =
      wide_norm && n_tokens >= 96 && extras &&
      routes_.hc_projection != route::HcProjection::kNone &&
      m.down.type == GgmlType::kQ8_0 &&
      route::HcDownF16Tiles(m.down.rows, m.down.cols) &&
      m.down.rows == c.hc_low_rank && m.up.type == GgmlType::kQ8_0 &&
      m.up.rows == c.HcDim() && m.up.cols == c.hc_low_rank;
  // EXL3 decode/verify reads the Q8_0 copy the prefill W8A8 route uses:
  // 3.4 instead of 6.6 MB per mixer and token step.
  const bool q8_decode_down = !q8_down && format_.decode_mixer_copies &&
                              !wide_norm && !MatrixRows(n_tokens) &&
                              !m.down_q8.empty();
  // EXL3 decode/verify: each down block finishes its own Q8_1 group of lo
  // (SiLU, scale, quantize) for the Q8_0 up projection: one launch fewer,
  // the same arithmetic, no block waiting for another.
  const bool q8_decode_silu =
      q8_decode_down && n_tokens <= kHcDecodeMaxRows &&
      route::HcDownSiluQ8(c.hc_count, c.hc_low_rank, m.down_q8.rows,
                          m.down_q8.cols) &&
      m.down_q8.type == GgmlType::kQ8_0 && m.up.type == GgmlType::kQ8_0 &&
      m.up.cols == c.hc_low_rank;
  const bool fused_down =
      !q8_down && !q8_decode_down && format_.decode_mixer_copies &&
      !wide_norm && !MatrixRows(n_tokens) && m.down.type == GgmlType::kF16 &&
      m.up.type == GgmlType::kF16 &&
      route::HcDownDeepF16(c.hc_count, c.hc_low_rank, m.down.rows, m.down.cols);
  // EXL3 prefill stores the HC gate as F16 (the Q8_0 up GEMM's F16-store
  // variant), halving its write and the vectorized epilogue's read.
  const bool half_gate = !fused_projection && format_.fixed_width_prefill &&
                         prefill_phase && !wide_norm && extras &&
                         route::HcVec4Epilogue(c.hc_count, c.hidden_size) &&
                         m.up.type == GgmlType::kQ8_0 && m.up.rows % 8 == 0 &&
                         DenseF16Route(m.up, n_tokens) &&
                         m.up.cols <= half_input_cols_;
  if (fused_projection) {
    // The up projection writes x_half; keep its input in the gate buffer.
    if (!HcDownF16Gemm(m.down.data, xn_input.tiled,
                       reinterpret_cast<__half*>(s_.hc_gate), n_tokens, stream_,
                       m.down.rows, m.down.cols)) {
      AssignError(error_msg, "fused HC down projection failed");
      return false;
    }
  } else {
    if (wide_norm || q8_down) {
      const DeviceTensor& down = q8_down ? m.down_q8 : m.down;
      if (!W8A8Gemm(down.data, xn_input.tiled, s_.lo, n_tokens, down.rows,
                    down.cols, stream_)) {
        AssignError(error_msg, "W8A8 mixer down projection failed");
        return false;
      }
    } else if (q8_decode_silu) {
      Q8Input q;
      if (!Quantize(stream_, xn, n_tokens, m.down_q8.cols, &q, error_msg,
                    xn_input.q8))
        return false;
      if (!HcDownSiluQ8_1(
              m.down_q8.data, q.data, s_.lo,
              1.0F / static_cast<float>(c.hc_count), n_tokens,
              static_cast<std::uint32_t>(
                  qfn_mmq_q8_1_bytes(1, static_cast<int>(c.hc_low_rank)) / 36 *
                  32),
              s_.lo_q8_1, stream_, m.down_q8.cols)) {
        AssignError(error_msg, "fused HC down projection failed");
        return false;
      }
    } else if (q8_decode_down) {
      if (!Dense({stream_, exl3_, nullptr, xn_input}, m.down_q8, xn, s_.lo,
                 n_tokens, error_msg))
        return false;
    } else if (fused_down) {
      HcDownSiluF16(m.down.data, xn, s_.lo, n_tokens, stream_, m.down.rows,
                    m.down.cols);
    } else if (!Dense({stream_, exl3_, nullptr, xn_input}, m.down, xn, s_.lo,
                      n_tokens, error_msg)) {
      return false;
    }
    const float scale = 1.0F / static_cast<float>(c.hc_count);
    const std::uint32_t lo_q8_cols = static_cast<std::uint32_t>(
        qfn_mmq_q8_1_bytes(1, static_cast<int>(c.hc_low_rank)) / 36 * 32);
    if (q8_decode_silu ||
        (!MatrixRows(n_tokens) && m.up.type == GgmlType::kQ8_0 &&
         m.up.cols == c.hc_low_rank &&
         SiluScaleQ8_1(s_.lo, scale, n_tokens, c.hc_low_rank, lo_q8_cols,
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
        if (!HcUpF16Gemm(m.up.data, static_cast<const __half*>(s_.x_half),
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
  const bool fused_inject =
      inject != nullptr && !m.inject.empty() && m.inject.type == GgmlType::kF32;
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
      // Flash-Next's eight-row-tile groups or Qwen4's 32 (route::
      // HcProjection): the same arguments, the same outputs.
      const auto mix = routes_.hc_projection == route::HcProjection::kRowGroup32
                           ? qwen4::HcMixF16Gemm32
                           : HcMixF16Gemm;
      if (!mix(m.up.data, reinterpret_cast<const __half*>(s_.hc_gate),
               xn_input.half,
               fused_inject && !inject_done ? m.inject.f32() : nullptr,
               half_only || no_f32 ? nullptr : mixed,
               static_cast<__half*>(s_.x_half), half_only ? nullptr : s_.x_q8t,
               inject, n_tokens, c.hidden_size, c.hc_low_rank, stream_)) {
        AssignError(error_msg, "fused HC projection failed");
        return false;
      }
    } else {
      HcMixEpilogueVec4F16(xn_input.half, s_.hc_gate,
                           fused_inject ? m.inject.f32() : nullptr, mixed,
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
                               fused_inject ? m.inject.f32() : nullptr, mixed,
                               inject, n_tokens, c.hidden_size, stream_,
                               mixed_half, gate_half, norm.update);
    else
      half_written = HcMixEpilogueVec4(
          xn, s_.hc_gate, fused_inject ? m.inject.f32() : nullptr, mixed,
          inject, n_tokens, c.hidden_size, c.hc_count, stream_, mixed_half,
          gate_half);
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
    if (HcMixEpilogue(xn, s_.hc_gate, fused_inject ? m.inject.f32() : nullptr,
                      mixed, inject, n_tokens, c.hidden_size, c.hc_count,
                      stream_, q8 ? s_.mixed_q8_1 : nullptr, slabs))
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

}  // namespace gufo::models::qwen4exp::rocm
