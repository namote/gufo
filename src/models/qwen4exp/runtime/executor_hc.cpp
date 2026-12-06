// Hyper-connection streams: the residual combine and the HC mix.

#include <set>

#include "src/models/qwen4exp/runtime/combine_plan.hpp"
#include "src/models/qwen4exp/runtime/executor_internal.hpp"

namespace gufo::models::qwen4exp::rocm {

void Executor::ApplyPendingResidual() const {
  const PendingResidual p = std::exchange(handoff_.exl3_res_pending, {});
  if (p.res != nullptr)
    HcApplyDeferred(p.res, p.update.block_out, p.update.w, p.rows,
                    config().hidden_size, stream_);
}

void Executor::PendingMoeEpilogue(std::uint32_t n_tokens) const {
  const Config& c = config();
  MoeEpilogue(s_.down_e, s_.weights, s_.shexp_out, s_.router + c.num_experts,
              c.num_experts + 1, s_.block_out, n_tokens, c.num_experts_used,
              c.hidden_size, stream_);
}

void Executor::FlushPendingCombine(const PendingCombine& p) const {
  if (p.mixer == nullptr)
    return;
  const Config& c = config();
  if (p.moe)
    PendingMoeEpilogue(p.n);
  HcCombineQ8_1(p.res, p.block_out, p.inject, p.inject_parts, p.gamma, p.xn,
                p.xn_q8, p.n, c.hidden_size, c.hc_count, c.rms_eps, stream_);
}

struct Executor::CombinePrograms {
  using Cache = core::plan::PlanCache<route::CombineLayout>;
  std::set<const DeviceMixer*> fused_mixers;
  Cache cache;
  CombinePrograms(route::CombineGeometry geometry,
                  const core::plan::KernelTable& kernels)
      : cache(
            route::PriorResidual * 2 - 1,
            [&](unsigned key) { return route::SelectCombine(geometry, key); },
            [&](route::CombineLayout layout) {
              return route::BuildCombinePlan(layout, kernels);
            }) {}
};

struct Executor::CombineCall {
  const Executor& e;
  const route::CombineLayout& plan;
  float* res;
  const float* gamma;
  unsigned rows;
  const float* inject;
  AbliterationSite ablation;
  const DeviceMixer* next;
  MoeOutput moe;
  PendingCombine* pending;
  bool half_prior;
  DeferredResidual prior;
  const Config& c = e.config();
  const Scratch& s = e.s_;
  ConvertedRows result{};
  bool settle_half() {
    HcApplyDeferred(res, s.block_out, s.hc_defer_w, rows, c.hidden_size,
                    e.stream_);
    return true;
  }
  bool sum_vector() {
    e.PendingMoeEpilogue(rows);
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
  bool next_mixer() {
    *pending = {
        next, res,       gamma, s.block_out, s.inject, e.handoff_.inject_parts,
        s.xn, s.xn_q8_1, rows,  plan.fused};
    result.q8 = s.xn_q8_1;
    return true;
  }
  bool decode() {
    result.q8 = s.xn_q8_1;
    return HcCombineQ8_1(res, s.block_out, s.inject, e.handoff_.inject_parts,
                         gamma, s.xn, s.xn_q8_1, rows, c.hidden_size,
                         c.hc_count, c.rms_eps, e.stream_);
  }
  bool wide() {
    const float* fused_inject = plan.defer && rows >= 96 ? inject : nullptr;
    e.handoff_.res_deferred = HcCombineF16(
        res, s.block_out, s.inject, e.handoff_.inject_parts, gamma, s.xn_half,
        s.xn_q8t, rows, c.hidden_size, c.hc_count, c.rms_eps, e.stream_,
        plan.defer ? s.hc_defer_w : nullptr, s.inject, fused_inject);
    if (e.handoff_.res_deferred)
      e.handoff_.inject_fused = fused_inject;
    result = {.tiled = s.xn_q8t, .half = s.xn_half};
    return true;
  }
  bool moe_half() {
    const float* fused_inject =
        half_prior && gamma && rows >= 96 ? inject : nullptr;
    e.handoff_.inject_fused = fused_inject;
    if (gamma)
      result = {.tiled = s.xn_q8t, .half = s.xn_half};
    return HcCombineMoeF16(
        res, reinterpret_cast<const __half*>(s.down_e), s.weights, s.shexp_out,
        s.router + c.num_experts, c.num_experts + 1, c.num_experts_used,
        s.inject, e.handoff_.inject_parts, gamma, s.xn_half, s.xn_q8t, rows,
        c.hidden_size, c.hc_count, c.rms_eps, e.stream_,
        half_prior ? s.block_out : nullptr, half_prior ? s.hc_defer_w : nullptr,
        s.inject, fused_inject);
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
    float* scale = half || tiled ? s.xn_scale : nullptr;
    const bool defer = plan.defer && scale;
    if (HcCombine(res, s.block_out, s.inject, e.handoff_.inject_parts, gamma,
                  s.xn, rows, c.hidden_size, c.hc_count, c.rms_eps, e.stream_,
                  e.format_.fixed_width_prefill && !prefill_phase,
                  e.format_.fixed_width_prefill && prefill_phase,
                  half ? static_cast<__half*>(s.x_half) : nullptr, scale,
                  plan.fused ? &expert : nullptr, tiled ? s.xn_q8t : nullptr,
                  defer ? s.hc_defer_w : nullptr, prior)) {
      if (defer)
        e.handoff_.exl3_res_pending = {res, {s.block_out, s.hc_defer_w}, rows};
      if (scale)
        e.handoff_.xn_deferred = {res, gamma, rows};
      if (half)
        result.half = static_cast<__half*>(s.x_half);
      if (tiled)
        result.tiled = s.xn_q8t;
    }
    return true;
  }
};

void Executor::PrepareCombinePlans() {
  using C = CombineCall;
  using core::plan::FamilyKernel;
  const core::plan::KernelTable kernels{
      {"sum_half", FamilyKernel<C, &C::sum_half>},
      {"sum_vector", FamilyKernel<C, &C::sum_vector>},
      {"sum_exl3", FamilyKernel<C, &C::sum_exl3>},
      {"ablate", FamilyKernel<C, &C::ablate>},
      {"settle_half", FamilyKernel<C, &C::settle_half>},
      {"hc_moe_half", FamilyKernel<C, &C::moe_half>},
      {"next_mixer", FamilyKernel<C, &C::next_mixer>},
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
  auto add = [&](const DeviceMixer& m) {
    if (hc_fused_state_ && format_.fused_decode_kernels &&
        routes_.fused_hc_mixer != route::FusedHcMixerKernel::kNone &&
        UnpaddedQ8(c.HcDim()) && UnpaddedQ8(c.hidden_size) && !m.down.exl3 &&
        m.down.type == GgmlType::kQ8_0 && m.down.rows == c.hc_low_rank &&
        m.down.cols == c.HcDim() && !m.up.exl3 &&
        m.up.type == GgmlType::kQ8_0 && m.up.rows == c.HcDim() &&
        m.up.cols == c.hc_low_rank)
      plans->fused_mixers.insert(&m);
  };
  for (const auto& l : model_->layers()) {
    add(l.hc_attn);
    add(l.hc_ffn);
  }
  if (model_->has_mtp()) {
    add(model_->mtp().hc_attn);
    add(model_->mtp().hc_ffn);
  }
  combine_plans_ = std::move(plans);
}

bool Executor::FusedMixer(const DeviceMixer& m, unsigned rows) const {
  return !MatrixRows(rows) && rows && combine_plans_->fused_mixers.contains(&m);
}

ConvertedRows Executor::Combine(float* res, const float* gamma, unsigned rows,
                                const float* inject, bool defer_res,
                                AbliterationSite ablation,
                                const DeviceMixer* next,
                                bool defer_wmma_residual, MoeOutput moe,
                                PendingCombine* pending) const {
  const auto& c = config();
  const bool half_prior = std::exchange(handoff_.res_deferred, false);
  const unsigned key =
      unsigned(moe.kind) | bool(gamma) * route::Norm |
      MatrixRows(rows) * route::Matrix | prefill_phase * route::Prompt |
      (rows <= scratch_rows_ && c.HcDim() <= half_input_cols_) *
          route::FitsNorm |
      ablation.on() * route::Ablate |
      (pending && next && FusedMixer(*next, rows)) * route::NextMixer |
      ((gamma && MatrixRows(rows) && wide_mixer_)
           ? (defer_wmma_residual && c.hc_count == 4)
           : defer_res) *
          route::DeferResidual |
      half_prior * route::HalfResidual |
      bool(handoff_.exl3_res_pending.res) * route::PriorResidual;
  const auto& program = combine_plans_->cache[key];
  DeferredResidual prior{};
  if (program.layout.fused && moe.kind == MoeOutput::kExl3 &&
      handoff_.exl3_res_pending.res == res &&
      handoff_.exl3_res_pending.rows == rows)
    prior = std::exchange(handoff_.exl3_res_pending, {}).update;
  ApplyPendingResidual();
  handoff_.inject_fused = nullptr;
  handoff_.xn_deferred = {};
  CombineCall call{*this,    program.layout, res, gamma,   rows,       inject,
                   ablation, next,           moe, pending, half_prior, prior};
  if (!RunLayerPlan(program.launches, &call, nullptr))
    throw std::logic_error("bound HC combine rejected its operands");
  return call.result;
}

bool Executor::FusedHcMix(const DeviceMixer& m, const PendingCombine& p,
                          float* mixed, float* inject, std::uint32_t n_tokens,
                          std::string* error_msg, bool* handled,
                          const DeviceTensor* next_weight,
                          ConvertedRows* mixed_rows) const {
  *handled = false;
  const Config& c = config();
  const bool fused_inject =
      inject != nullptr && !m.inject.empty() && m.inject.type == GgmlType::kF32;
  // The combine, both projections, SiLU and the epilogue in one launch, with
  // the outputs and producer-written Q8_1 rows of the separate kernels.
  HcFusedMix mix{
      m.down.data,
      m.up.data,
      p.res,
      p.block_out,
      p.inject,
      p.inject_parts,
      p.gamma,
      p.xn,
      p.xn_q8,
      s_.lo,
      s_.lo_q8_1,
      static_cast<std::uint32_t>(
          qfn_mmq_q8_1_bytes(1, static_cast<int>(c.hc_low_rank)) / 36 * 32),
      fused_inject ? m.inject.f32() : nullptr,
      mixed,
      s_.mixed_q8_1,
      fused_inject ? inject : nullptr,
      c.hidden_size,
      c.hc_count,
      c.hc_low_rank,
      c.rms_eps,
      1.0F / static_cast<float>(c.hc_count)};
  if (next_weight != nullptr && !next_weight->empty() &&
      reinterpret_cast<std::uintptr_t>(next_weight->data) % 16 == 0) {
    mix.next = next_weight->data;
    mix.next_bytes =
        std::min(kMixNextBytes, WeightBytes(*next_weight)) / 16 * 16;
  }
  if (p.moe) {
    mix.moe_out = s_.down_e;
    mix.moe_weights = s_.weights;
    mix.moe_shared = s_.shexp_out;
    mix.moe_gate = s_.router + c.num_experts;
    mix.moe_gate_stride = c.num_experts + 1;
    mix.moe_k = c.num_experts_used;
    mix.moe_block_out = p.block_out;
  }
  // A rejected launch ran nothing: the caller takes the separate kernels.
  const bool launched =
      routes_.fused_hc_mixer == route::FusedHcMixerKernel::kHidden2048Rank256
          ? HcMixQ8FusedQwen4(hc_fused_state_, mix, n_tokens, stream_)
          : HcMixQ8Fused(hc_fused_state_, mix, n_tokens, stream_);
  if (!launched)
    return false;
  *handled = true;
  handoff_.inject_fused = nullptr;
  if (mixed_rows)
    mixed_rows->q8 = s_.mixed_q8_1;
  handoff_.inject_parts = fused_inject ? HcInjectParts(c.hidden_size) : 1;
  // A quantized inject projection (the draft block's) reads the F32 norm.
  return inject == nullptr || m.inject.empty() || fused_inject ||
         Dense({stream_, exl3_, nullptr, {.q8 = p.xn_q8}}, m.inject, s_.xn,
               inject, n_tokens, error_msg);
}

bool Executor::HcMix(const DeviceMixer& m, const float* res, bool normed,
                     float* mixed, float* inject, std::uint32_t n_tokens,
                     std::string* error_msg, bool half_only, bool no_f32,
                     std::span<const DeviceTensor* const> rotate_for,
                     const DeviceTensor* next_weight,
                     const std::uint16_t** rotated, ConvertedRows xn_input,
                     ConvertedRows* mixed_rows, PendingCombine* pending) const {
  const Config& c = config();
  if (mixed_rows)
    *mixed_rows = {};
  if (!normed)
    xn_input = {};
  const bool wide_norm = xn_input.half && xn_input.tiled;
  if (rotated)
    *rotated = nullptr;
  if (pending && pending->mixer) {
    const auto p = std::exchange(*pending, {});
    if (normed && p.mixer == &m && p.res == res && p.n == n_tokens &&
        !half_only && !no_f32) {
      bool handled = false;
      const bool ok = FusedHcMix(m, p, mixed, inject, n_tokens, error_msg,
                                 &handled, next_weight, mixed_rows);
      if (handled)
        return ok;
    }
    FlushPendingCombine(p);
  }
  // Without `normed` this mixer's grouped norm of res is computed here (F32);
  // otherwise the previous combine produced it, as F16 plus tiled Q8 on the
  // wide route or as F32 in s_.xn (with its Q8_1 rows on a decode batch).
  // A deferred norm feeds only the vectorized epilogue below (and the F16
  // down projection through its half input). Other readers get the F32
  // rows the combine left out, in its own expression.
  // The combine's tiled Q8 norm of this mixer's input, for its W8A8 down.
  const bool q8_down = !wide_norm && xn_input.tiled && !m.down_q8.empty();
  // A deferred update of exactly this residual is added by the norm readers
  // below; any other pending one is written out first.
  if (handoff_.exl3_res_pending.res != nullptr &&
      (!normed || handoff_.exl3_res_pending.res != res ||
       handoff_.exl3_res_pending.rows != n_tokens))
    ApplyPendingResidual();
  const DeferredResidual prior = handoff_.exl3_res_pending.update;
  bool norm_from_res = false;
  if (normed && handoff_.xn_deferred.res != nullptr) {
    const DeferredNorm d = handoff_.xn_deferred;
    const bool other_inject = inject != nullptr && !m.inject.empty() &&
                              m.inject.type != GgmlType::kF32;
    const bool half_down = xn_input.half != nullptr;
    norm_from_res = res == d.res && m.norm.f32() == d.gamma &&
                    n_tokens == d.rows && MatrixRows(n_tokens) &&
                    route::HcVec4Epilogue(c.hc_count, c.hidden_size) &&
                    !other_inject && (half_down || q8_down);
    if (!norm_from_res)
      HcNormFromRes(d.res, d.gamma, s_.xn_scale, s_.xn, d.rows, c.hidden_size,
                    stream_, d.res == res ? prior : DeferredResidual{});
  }
  const DeferredNorm deferred_norm = handoff_.xn_deferred;
  handoff_.xn_deferred = {};
  if (!normed) {
    RmsNormRows(res, m.norm.f32(), s_.xn, n_tokens, c.HcDim(), c.hc_count,
                c.rms_eps, stream_);
  }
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
      if (!Quantize(stream_, s_.xn, n_tokens, m.down_q8.cols, &q, error_msg,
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
      if (!Dense({stream_, exl3_, nullptr, xn_input}, m.down_q8, s_.xn, s_.lo,
                 n_tokens, error_msg))
        return false;
    } else if (fused_down) {
      HcDownSiluF16(m.down.data, s_.xn, s_.lo, n_tokens, stream_, m.down.rows,
                    m.down.cols);
    } else if (!Dense({stream_, exl3_, nullptr, xn_input}, m.down, s_.xn, s_.lo,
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
  const bool inject_done = fused_inject && inject == s_.inject &&
                           handoff_.inject_fused != nullptr &&
                           handoff_.inject_fused == m.inject.f32();
  handoff_.inject_fused = nullptr;
  // A separate inject projection can overwrite the half workspace. Keep
  // the full mixed row available for the following projection in that case.
  half_only =
      half_only && (inject == nullptr || m.inject.empty() || fused_inject);
  const float* xn = s_.xn;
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
    if (norm_from_res)
      HcMixEpilogueVec4FromRes(
          deferred_norm.res, deferred_norm.gamma, s_.xn_scale, s_.hc_gate,
          fused_inject ? m.inject.f32() : nullptr, mixed, inject, n_tokens,
          c.hidden_size, stream_, mixed_half, gate_half, prior);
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
  handoff_.inject_parts = fused_inject
                              ? (vectorized ? HcInjectPartsVec4(c.hidden_size)
                                            : HcInjectParts(c.hidden_size))
                              : 1;
  if (inject != nullptr && !m.inject.empty() && !fused_inject) {
    // A quantized inject projection (the draft block's) reads an F32 norm;
    // on the wide route the combine only produced F16, so norm again.
    if (wide_norm) {
      xn_input = {};
      ApplyPendingResidual();
      // The norm reads the residual itself: a combine's deferred update of
      // it (handoff_.res_deferred) is owed first, and the combine that would
      // have applied it then finds nothing deferred.
      if (handoff_.res_deferred && res == s_.res) {
        HcApplyDeferred(s_.res, s_.block_out, s_.hc_defer_w, n_tokens,
                        c.hidden_size, stream_);
        handoff_.res_deferred = false;
      }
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
