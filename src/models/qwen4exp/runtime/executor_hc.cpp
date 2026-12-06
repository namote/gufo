// Hyper-connection streams: the residual combine and the HC mix.

#include "src/models/qwen4exp/runtime/executor_internal.hpp"

namespace gufo::models::qwen4exp::rocm {

void Executor::ApplyPendingResidual() const {
  const PendingResidual p = std::exchange(handoff_.exl3_res_pending, {});
  if (p.res != nullptr)
    HcApplyDeferred(p.res, p.update.block_out, p.update.w, p.rows,
                    config().hidden_size, stream_);
}

bool Executor::FusedMixer(const DeviceMixer& m, std::uint32_t n_tokens) const {
  // GGUF Q8_0 projections of the model geometry only: EXL3 mixers keep the
  // separate kernels, whose epilogue also rotates the next projections'
  // input slabs, and a mixer in another format keeps them too.
  const Config& c = config();
  // One counter block per executor, used in stream order on stream_.
  return hc_fused_state_ != nullptr && stream_ != side_stream_ &&
         format_.fused_decode_kernels && !MatrixRows(n_tokens) &&
         n_tokens >= 1 && n_tokens <= kVecBatch &&
         routes_.fused_hc_mixer != route::FusedHcMixerKernel::kNone &&
         UnpaddedQ8(c.HcDim()) && UnpaddedQ8(c.hidden_size) &&
         m.down.exl3 == nullptr && m.down.type == GgmlType::kQ8_0 &&
         m.down.rows == c.hc_low_rank && m.down.cols == c.HcDim() &&
         m.up.exl3 == nullptr && m.up.type == GgmlType::kQ8_0 &&
         m.up.rows == c.HcDim() && m.up.cols == c.hc_low_rank;
}

void Executor::PendingMoeEpilogue(std::uint32_t n_tokens) const {
  const Config& c = config();
  MoeEpilogue(s_.down_e, s_.weights, s_.shexp_out, s_.router + c.num_experts,
              c.num_experts + 1, s_.block_out, n_tokens, c.num_experts_used,
              c.hidden_size, stream_);
}

void Executor::FlushPendingCombine() const {
  const PendingCombine p = std::exchange(handoff_.pending_combine, {});
  if (p.mixer == nullptr)
    return;
  const Config& c = config();
  if (p.moe)
    PendingMoeEpilogue(p.n);
  HcCombineQ8_1(p.res, p.block_out, p.inject, p.inject_parts, p.gamma, p.xn,
                p.xn_q8, p.n, c.hidden_size, c.hc_count, c.rms_eps, stream_);
}

void Executor::Combine(float* res, const float* gamma, std::uint32_t n_tokens,
                       const float* inject_w, bool defer_res,
                       AbliterationSite ablation, const DeviceMixer* next,
                       bool defer_wmma_residual) const {
  const Config& c = config();
  FlushPendingCombine();  // only a combine without its mixer leaves one
  handoff_.inject_fused = nullptr;
  // A GGUF decode combine whose next mixer runs immediately after joins that
  // mixer's single launch, with the MoE epilogue Moe left to it (both read
  // and write exactly what the separate kernels below would).
  const bool moe_vec = std::exchange(handoff_.moe_vec_pending, false);
  const bool fuse_next =
      next != nullptr && gamma != nullptr && !ablation.on() &&
      FusedMixer(*next, n_tokens) &&
      handoff_.exl3_moe_pending.layer == nullptr &&
      handoff_.exl3_res_pending.res == nullptr && !handoff_.moe_pending &&
      !handoff_.res_deferred &&
      (!moe_vec || c.num_experts_used <= kFusedMoeEpilogueSlots);
  if (moe_vec && !fuse_next)
    PendingMoeEpilogue(n_tokens);
  handoff_.xn_deferred = {};  // s_.xn is rewritten (or left stale) below
  handoff_.xn_q8t_norm = {};
  // An EXL3 prefill MoE output left to this combine: the four-lane kernel
  // below forms it; any other route gets it in s_.block_out first.
  Exl3PrefillMoeRows exl3_moe{};
  bool exl3_moe_fused = false;
  if (handoff_.exl3_moe_pending.layer != nullptr) {
    const PendingExl3Moe pending = handoff_.exl3_moe_pending;
    handoff_.exl3_moe_pending = {};
    const auto& d = pending.layer->ffn_down_exps;
    const auto scratch = Exl3PrefillView();
    exl3_moe_fused = !ablation.on() && prefill_phase &&
                     pending.rows == n_tokens &&
                     route::HcFourLaneCombine(c.hc_count, c.hidden_size) &&
                     d.rows == c.hidden_size && !handoff_.moe_pending &&
                     !handoff_.res_deferred &&
                     !(wide_mixer_ && MatrixRows(n_tokens) && gamma != nullptr);
    if (!exl3_moe_fused || handoff_.exl3_res_pending.res != res ||
        handoff_.exl3_res_pending.rows != n_tokens)
      ApplyPendingResidual();  // the combine below rewrites block_out
    if (exl3_moe_fused) {
      exl3_moe = {d.device_exl3,
                  s_.ids,
                  scratch.inverse,
                  scratch.out,
                  s_.weights,
                  s_.shexp_out,
                  s_.router + c.num_experts,
                  c.num_experts + 1,
                  c.num_experts_used,
                  d.rows};
    } else {
      Exl3PrefillCombine(*pending.layer, scratch, s_.ids, pending.rows,
                         c.num_experts_used, s_.weights, s_.shexp_out,
                         s_.router + c.num_experts, c.num_experts + 1,
                         s_.block_out, stream_);
    }
  }
  // The fused EXL3 MoE combine adds a deferred attention update itself;
  // any other route gets it in res first.
  const DeferredResidual prior =
      exl3_moe_fused ? std::exchange(handoff_.exl3_res_pending, {}).update
                     : DeferredResidual{};
  ApplyPendingResidual();
  // Wide batches hand the next mixer an F16 norm for its epilogue and the
  // same norm quantized into the tiled Q8 layout for its W8A8 down
  // projection: half the bytes for the combine and the epilogue, and no
  // separate activation pass for the projection.
  handoff_.xn_half = wide_mixer_ && MatrixRows(n_tokens) && gamma != nullptr;
  staging_.xn_q8_ready = {};  // s_.xn is rewritten (or left stale) below
  // The next mixer's inject pass reads only the F16 norm written here.
  const float* fused_inject =
      handoff_.xn_half && n_tokens >= 96 ? inject_w : nullptr;
  bool deferred = handoff_.res_deferred;
  handoff_.res_deferred = false;
  if (handoff_.moe_pending) {
    // The MoE epilogue was deferred to this combine (see Moe), and with it
    // the previous combine's residual update when that was deferred too.
    handoff_.moe_pending = false;
    const auto* down = reinterpret_cast<const __half*>(s_.down_e);
    const float* fused_w = deferred ? fused_inject : nullptr;
    if (!ablation.on() && wide_mixer_ && MatrixRows(n_tokens) &&
        HcCombineMoeF16(
            res, down, s_.weights, s_.shexp_out, s_.router + c.num_experts,
            c.num_experts + 1, c.num_experts_used, s_.inject,
            handoff_.inject_parts, gamma, s_.xn_half, s_.xn_q8t, n_tokens,
            c.hidden_size, c.hc_count, c.rms_eps, stream_,
            deferred ? s_.block_out : nullptr,
            deferred ? s_.hc_defer_w : nullptr, s_.inject, fused_w)) {
      handoff_.inject_fused = fused_w;
      return;
    }
    if (deferred) {
      HcApplyDeferred(res, s_.block_out, s_.hc_defer_w, n_tokens, c.hidden_size,
                      stream_);
      deferred = false;  // block_out below becomes MoE output, not attention
    }
    MoeEpilogueVec4F16(down, s_.weights, s_.shexp_out,
                       s_.router + c.num_experts, c.num_experts + 1,
                       s_.block_out, n_tokens, c.num_experts_used,
                       c.hidden_size, stream_);
  }
  if (deferred) {
    // Only a fused MoE combine follows a deferring one; settle the update
    // before anything else reads the residual.
    HcApplyDeferred(res, s_.block_out, s_.hc_defer_w, n_tokens, c.hidden_size,
                    stream_);
  }
  ProjectAbliteration(s_.block_out, n_tokens, ablation);
  if (handoff_.xn_half) {
    // The FFN combine that follows rereads this block output (42 MB at
    // 4,096 tokens) instead of this combine writing the residual and the
    // next reading it back (168 MB each).
    const bool defer_now = defer_wmma_residual && c.hc_count == 4;
    handoff_.res_deferred =
        HcCombineF16(res, s_.block_out, s_.inject, handoff_.inject_parts, gamma,
                     s_.xn_half, s_.xn_q8t, n_tokens, c.hidden_size, c.hc_count,
                     c.rms_eps, stream_, defer_now ? s_.hc_defer_w : nullptr,
                     s_.inject, defer_now ? fused_inject : nullptr);
    if (handoff_.res_deferred)
      handoff_.inject_fused = fused_inject;
    return;
  }
  if (fuse_next) {
    handoff_.pending_combine = {next,         res,        gamma,
                                s_.block_out, s_.inject,  handoff_.inject_parts,
                                s_.xn,        s_.xn_q8_1, n_tokens,
                                moe_vec};
    staging_.xn_q8_ready = {s_.xn, s_.xn_q8_1, n_tokens, c.HcDim()};
    return;
  }
  // A decode batch's next mixer quantizes xn for its down projection: the
  // combine writes those rows as well.
  // (Not for EXL3 prefill: every prefill chunk, tails included, must take
  // the same combine below.)
  if (!(prefill_phase && format_.fixed_width_prefill) &&
      !MatrixRows(n_tokens) && UnpaddedQ8(c.HcDim()) &&
      HcCombineQ8_1(res, s_.block_out, s_.inject, handoff_.inject_parts, gamma,
                    s_.xn, s_.xn_q8_1, n_tokens, c.hidden_size, c.hc_count,
                    c.rms_eps, stream_)) {
    staging_.xn_q8_ready = {s_.xn, s_.xn_q8_1, n_tokens, c.HcDim()};
    return;
  }
  // EXL3: prefill takes the four-lane combine at every chunk width (28 %
  // less time at 2,048 tokens); decode/verify keep the per-stream kernel.
  const bool fixed_width = format_.fixed_width_prefill;
  // The next mixer's plain down projection reads this norm as F16: the
  // combine stores that copy too instead of a separate narrowing pass
  // rereading the F32 row.
  const bool half_norm = fixed_width && prefill_phase &&
                         n_tokens <= scratch_rows_ &&
                         c.HcDim() <= half_input_cols_;
  // Its F32 copy is then left out as well: the mixer recomputes it from the
  // residual and these scales.
  float* const xn_scale =
      half_norm && MatrixRows(n_tokens) ? s_.xn_scale : nullptr;
  // With Q8_0 mixer down weights the down projection is W8A8 and reads the
  // norm as tiled Q8 rows at every prefill width; no F16 copy is needed.
  const bool q8_norm = half_norm && hc_down_q8_;
  // The FFN mixer then recomputes the norm from res (HcMixEpilogueVec4FromRes
  // / HcNormFromRes) and the next combine rereads res: both add this
  // combine's update themselves, so res is not written here (one FP32
  // residual write and reread fewer per layer).
  const bool defer_now = defer_res && fixed_width && prefill_phase &&
                         xn_scale != nullptr && !exl3_moe_fused &&
                         route::HcFourLaneCombine(c.hc_count, c.hidden_size);
  if (HcCombine(
          res, s_.block_out, s_.inject, handoff_.inject_parts, gamma, s_.xn,
          n_tokens, c.hidden_size, c.hc_count, c.rms_eps, stream_,
          fixed_width && !prefill_phase, fixed_width && prefill_phase,
          half_norm && !q8_norm ? static_cast<__half*>(s_.x_half) : nullptr,
          xn_scale, exl3_moe_fused ? &exl3_moe : nullptr,
          q8_norm ? s_.xn_q8t : nullptr, defer_now ? s_.hc_defer_w : nullptr,
          prior)) {
    if (defer_now)
      handoff_.exl3_res_pending = {
          res, {s_.block_out, s_.hc_defer_w}, n_tokens};
    if (q8_norm) {
      handoff_.xn_q8t_norm = {res, gamma, n_tokens};
      if (staging_.half.source == s_.xn)
        staging_.half = {};
    } else {
      staging_.half = {s_.xn, n_tokens, c.HcDim(), RowFormat::kF16};
    }
    if (xn_scale != nullptr)
      handoff_.xn_deferred = {res, gamma, n_tokens};
  } else if (staging_.half.source == s_.xn) {
    staging_.half = {};  // the F32 norm was rewritten without its copy
  }
}

bool Executor::FusedHcMix(const DeviceMixer& m, const PendingCombine& p,
                          float* mixed, float* inject, std::uint32_t n_tokens,
                          std::string* error_msg, bool* handled,
                          const DeviceTensor* next_weight) const {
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
  staging_.q8 = {};
  staging_.half = {};
  staging_.mixed_q8_ready = {mixed, s_.mixed_q8_1, n_tokens, c.hidden_size};
  handoff_.inject_parts = fused_inject ? HcInjectParts(c.hidden_size) : 1;
  // A quantized inject projection (the draft block's) reads the F32 norm.
  return inject == nullptr || m.inject.empty() || fused_inject ||
         Dense({stream_, exl3_}, m.inject, s_.xn, inject, n_tokens, error_msg);
}

bool Executor::HcMix(const DeviceMixer& m, const float* res, bool normed,
                     float* mixed, float* inject, std::uint32_t n_tokens,
                     std::string* error_msg, bool half_only, bool no_f32,
                     std::span<const DeviceTensor* const> rotate_for,
                     const DeviceTensor* next_weight,
                     const std::uint16_t** rotated) const {
  const Config& c = config();
  staging_.mixed_q8_ready = {};  // `mixed` is rewritten below
  if (rotated)
    *rotated = nullptr;
  if (handoff_.pending_combine.mixer != nullptr) {
    const PendingCombine p = handoff_.pending_combine;
    if (normed && p.mixer == &m && p.res == res && p.n == n_tokens &&
        !half_only && !no_f32) {
      handoff_.pending_combine = {};
      bool handled = false;
      const bool ok = FusedHcMix(m, p, mixed, inject, n_tokens, error_msg,
                                 &handled, next_weight);
      if (handled)
        return ok;
      handoff_.pending_combine = p;  // rejected: the separate kernels below
    }
    // Another mixer follows after all, or the fused launch was rejected: run
    // the combine (and MoE epilogue) Combine left, then this mixer's kernels.
    FlushPendingCombine();
  }
  // Without `normed` this mixer's grouped norm of res is computed here (F32);
  // otherwise the previous combine produced it, as F16 plus tiled Q8 on the
  // wide route or as F32 in s_.xn (with its Q8_1 rows on a decode batch).
  // A deferred norm feeds only the vectorized epilogue below (and the F16
  // down projection through the half cache); any other reader gets the F32
  // rows the combine left out, in its own expression.
  // The combine's tiled Q8 norm of this mixer's input, for its W8A8 down.
  const bool q8_down = normed && prefill_phase && !m.down_q8.empty() &&
                       handoff_.xn_q8t_norm.res == res &&
                       handoff_.xn_q8t_norm.gamma == m.norm.f32() &&
                       handoff_.xn_q8t_norm.rows == n_tokens;
  handoff_.xn_q8t_norm = {};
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
    const bool half_down = staging_.half.source == s_.xn &&
                           staging_.half.rows == n_tokens &&
                           staging_.half.cols == c.HcDim();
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
    handoff_.xn_half = false;
    staging_.xn_q8_ready = {};
    if (staging_.half.source == s_.xn)
      staging_.half = {};
    // s_.xn is rewritten below: a tiled Q8 copy of its earlier rows is stale.
    // The writer is a batched mixer (HcMixBatch) or a wide down projection
    // before a layer without `next_norm` (the PLE layer).
    if (staging_.q8.source == s_.xn)
      staging_.q8 = {};
    RmsNormRows(res, m.norm.f32(), s_.xn, n_tokens, c.HcDim(), c.hc_count,
                c.rms_eps, stream_);
  }
  const bool extras =
      n_tokens <= scratch_rows_ && c.hidden_size <= model_->max_half_cols();
  const bool fused_projection =
      handoff_.xn_half && n_tokens >= 96 && extras &&
      routes_.hc_projection != route::HcProjection::kNone &&
      m.down.type == GgmlType::kQ8_0 &&
      route::HcDownF16Tiles(m.down.rows, m.down.cols) &&
      m.down.rows == c.hc_low_rank && m.up.type == GgmlType::kQ8_0 &&
      m.up.rows == c.HcDim() && m.up.cols == c.hc_low_rank;
  // EXL3 decode/verify reads the Q8_0 copy the prefill W8A8 route uses:
  // 3.4 instead of 6.6 MB per mixer and token step.
  const bool q8_decode_down = !q8_down && format_.decode_mixer_copies &&
                              !handoff_.xn_half && !MatrixRows(n_tokens) &&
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
      !handoff_.xn_half && !MatrixRows(n_tokens) &&
      m.down.type == GgmlType::kF16 && m.up.type == GgmlType::kF16 &&
      route::HcDownDeepF16(c.hc_count, c.hc_low_rank, m.down.rows, m.down.cols);
  // EXL3 prefill stores the HC gate as F16 (the Q8_0 up GEMM's F16-store
  // variant), halving its write and the vectorized epilogue's read.
  const bool half_gate = !fused_projection && format_.fixed_width_prefill &&
                         prefill_phase && !handoff_.xn_half && extras &&
                         route::HcVec4Epilogue(c.hc_count, c.hidden_size) &&
                         m.up.type == GgmlType::kQ8_0 && m.up.rows % 8 == 0 &&
                         DenseF16Route(m.up, n_tokens) &&
                         m.up.cols <= half_input_cols_;
  if (fused_projection) {
    // The up projection writes x_half; keep its input in the gate buffer.
    if (!HcDownF16Gemm(m.down.data, s_.xn_q8t,
                       reinterpret_cast<__half*>(s_.hc_gate), n_tokens, stream_,
                       m.down.rows, m.down.cols)) {
      AssignError(error_msg, "fused HC down projection failed");
      return false;
    }
  } else {
    if (handoff_.xn_half || q8_down) {
      const DeviceTensor& down = q8_down ? m.down_q8 : m.down;
      if (!W8A8Gemm(down.data, s_.xn_q8t, s_.lo, n_tokens, down.rows, down.cols,
                    stream_)) {
        AssignError(error_msg, "W8A8 mixer down projection failed");
        return false;
      }
    } else if (q8_decode_silu) {
      Q8Input q;
      if (!Quantize(stream_, s_.xn, n_tokens, m.down_q8.cols, &q, error_msg,
                    true))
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
      if (!Dense({stream_, exl3_}, m.down_q8, s_.xn, s_.lo, n_tokens,
                 error_msg))
        return false;
    } else if (fused_down) {
      HcDownSiluF16(m.down.data, s_.xn, s_.lo, n_tokens, stream_, m.down.rows,
                    m.down.cols);
    } else if (!Dense({stream_, exl3_}, m.down, s_.xn, s_.lo, n_tokens,
                      error_msg)) {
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
  // A separate inject projection can overwrite the cached half input. Keep
  // the full mixed row available for the following projection in that case.
  half_only =
      half_only && (inject == nullptr || m.inject.empty() || fused_inject);
  const float* xn = s_.xn;
  const bool vectorized =
      handoff_.xn_half || (MatrixRows(n_tokens) &&
                           route::HcVec4Epilogue(c.hc_count, c.hidden_size));
  // `mixed` is being rewritten: whatever the input caches held of it is
  // stale. The wide F16 route also emits the F16 and tiled Q8 copies the
  // projections that follow read.
  staging_.q8 = {};
  staging_.half = {};
  if (handoff_.xn_half) {
    if (fused_projection) {
      // Flash-Next's eight-row-tile groups or Qwen4's 32 (route::
      // HcProjection): the same arguments, the same outputs.
      const auto mix = routes_.hc_projection == route::HcProjection::kRowGroup32
                           ? qwen4::HcMixF16Gemm32
                           : HcMixF16Gemm;
      if (!mix(m.up.data, reinterpret_cast<const __half*>(s_.hc_gate),
               s_.xn_half,
               fused_inject && !inject_done ? m.inject.f32() : nullptr,
               half_only || no_f32 ? nullptr : mixed,
               static_cast<__half*>(s_.x_half), half_only ? nullptr : s_.x_q8t,
               inject, n_tokens, c.hidden_size, c.hc_low_rank, stream_)) {
        AssignError(error_msg, "fused HC projection failed");
        return false;
      }
    } else {
      HcMixEpilogueVec4F16(s_.xn_half, s_.hc_gate,
                           fused_inject ? m.inject.f32() : nullptr, mixed,
                           extras ? static_cast<__half*>(s_.x_half) : nullptr,
                           extras ? s_.x_q8t : nullptr, inject, n_tokens,
                           c.hidden_size, stream_);
    }
    if (extras) {
      staging_.half = {mixed, n_tokens, c.hidden_size, RowFormat::kF16};
      if (!half_only || !fused_projection) {
        staging_.q8 = {mixed, n_tokens, c.hidden_size, RowFormat::kTiledQ8};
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
    if (half_written) {
      staging_.half = {mixed, n_tokens, c.hidden_size, RowFormat::kF16};
    }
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
    if (q8) {
      staging_.mixed_q8_ready = {mixed, s_.mixed_q8_1, n_tokens, c.hidden_size};
    }
  }
  handoff_.inject_parts = fused_inject
                              ? (vectorized ? HcInjectPartsVec4(c.hidden_size)
                                            : HcInjectParts(c.hidden_size))
                              : 1;
  if (inject != nullptr && !m.inject.empty() && !fused_inject) {
    // A quantized inject projection (the draft block's) reads an F32 norm;
    // on the wide route the combine only produced F16, so norm again.
    if (handoff_.xn_half) {
      staging_.xn_q8_ready = {};
      if (staging_.half.source == s_.xn)
        staging_.half = {};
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
    if (!Dense({stream_, exl3_}, m.inject, xn, inject, n_tokens, error_msg)) {
      return false;
    }
  }
  return true;
}

}  // namespace gufo::models::qwen4exp::rocm
