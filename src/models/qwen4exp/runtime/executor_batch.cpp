#include <algorithm>
#include <array>
#include <limits>
#include <stdexcept>
#include <utility>

#include "qfn_mmq.h"
#include "src/core/hip/managed_alloc.hpp"
#include "src/models/qwen4exp/draft_vocab.hpp"
#include "src/models/qwen4exp/kernels/rocm/kernels.hpp"
#include "src/models/qwen4exp/mtp_sampling.hpp"
#include "src/models/qwen4exp/route_policy.hpp"
#include "src/models/qwen4exp/runtime/executor.hpp"

namespace gufo::models::qwen4exp::rocm {
namespace {
/// Whether mmq's Q8_1 rows of width k carry no padding, so a producer's
/// contiguous element order is the layout (executor_internal.hpp).
bool UnpaddedQ8(std::uint32_t k) {
  return k % 32 == 0 &&
         qfn_mmq_q8_1_bytes(1, static_cast<int>(k)) == k / 32 * 36;
}

bool Fail(std::string* error, const std::string& message) {
  if (error != nullptr) {
    *error = message;
  }
  return false;
}

bool Check(hipError_t status, std::string* error) {
  return status == hipSuccess || Fail(error, std::string("batched forward: ") +
                                                 hipGetErrorString(status));
}

// A cancelled row stops touching its private state. Shared projections retain
// their row layout so cancellation cannot change a peer's arithmetic/order.
template<class Item>
bool AnyActive(std::span<const Item> items) {
  bool active = false;
  for (const auto& item : items)
    active |= item.session->CheckCancellation(nullptr);
  return active;
}

WeightType EmbeddingType(core::GgmlType type) {
  switch (type) {
    case core::GgmlType::kBF16:
      return WeightType::kBF16;
    case core::GgmlType::kF16:
      return WeightType::kF16;
    case core::GgmlType::kQ8_0:
      return WeightType::kQ8_0;
    case core::GgmlType::kF32:
      return WeightType::kF32;
    default:
      throw std::logic_error("unsupported qwen4exp embedding format");
  }
}

}  // namespace

Executor::Scratch Executor::RowScratch(const Scratch& b,
                                       std::uint32_t offset) const {
  const Config& c = config();
  const std::size_t r = offset;
  auto s = b;
  s.tokens += r;
  s.res += r * c.HcDim();
  s.xn += r * c.HcDim();
  s.xn_half += r * c.HcDim();
  s.lo += r * c.hc_low_rank;
  s.hc_gate += r * c.HcDim();
  s.mixed += r * c.hidden_size;
  s.inject += r * c.hc_count * HcInjectParts(c.hidden_size);
  s.block_out += r * c.hidden_size;
  s.qkv += r * c.SsmConvChannels();
  s.z += r * c.SsmValueDim();
  s.qkvz += r * (c.SsmConvChannels() + c.SsmValueDim());
  s.alpha_beta += r * 2 * c.ssm_num_v_heads;
  s.qn += r * c.SsmKeyDim();
  s.kn += r * c.SsmKeyDim();
  s.gdn_raw += r * c.SsmValueDim();
  s.gdn_out += r * c.SsmValueDim();
  s.qg += r * (2 * c.AttentionQDim() + 2 * c.AttentionKvDim());
  s.q += r * c.AttentionQDim();
  s.attn_gate += r * c.AttentionQDim();
  s.k += r * c.AttentionKvDim();
  s.v += r * c.AttentionKvDim();
  s.iq += r * c.indexer_heads * c.indexer_head_dim;
  s.ik += r * c.indexer_head_dim;
  s.mask += r * mask_words_;
  s.ctx += r * c.AttentionQDim();
  if (c.ple_layer >= 0) {
    s.ple_emb += r * c.PleEmbeddingDim();
    s.ple_key += r * c.HcDim();
    s.ple_value += r * c.hidden_size;
    s.ple_query += r * c.HcDim();
    s.ple_gated += r * c.HcDim();
    s.ple_norm += r * c.HcDim();
    s.ple_conv += r * c.HcDim();
  }
  s.router += r * (c.num_experts + 1);
  s.ids += r * c.num_experts_used;
  s.weights += r * c.num_experts_used;
  s.gate_e += r * c.num_experts_used * c.expert_ff;
  s.up_e += r * c.num_experts_used * c.expert_ff;
  s.down_e += r * c.num_experts_used * c.hidden_size;
  s.shexp_gate += r * c.shared_expert_ff;
  s.shexp_up += r * c.shared_expert_ff;
  s.shexp_out += r * c.hidden_size;
  s.shexp_half += r * c.shared_expert_ff;
  if (has_mtp()) {
    s.mtp_h += r * c.HcDim();
    s.mtp_embd += r * c.hidden_size;
    // This allocation aliases qkvz, but has a different row stride.
    s.mtp_eproj += r * c.hidden_size;
    s.mtp_res += r * c.HcDim();
  }
  // Activation staging, attention partials and convolution staging have
  // one consumer at a time on stream_. They remain at the allocation base.
  return s;
}

void Executor::UseScratch(const Scratch& scratch) const {
  // No pass switches scratch between a combine and its fused mixer; a
  // pending one is a cancelled pass's leftover and must not run.
  DropPendingDispatch();
  s_ = scratch;
  staging_.q8t_src = nullptr;
  staging_.half_src = nullptr;
  handoff_.xn_half = false;
  handoff_.xn_deferred = {};
  handoff_.xn_q8t_norm = {};
  handoff_.exl3_moe_defer = false;
  handoff_.exl3_moe_pending = {};
  handoff_.moe_pending = false;
}

bool Executor::AllocateBatch(std::string* error) const {
  const Config& c = config();
  if (batch_logits_ == nullptr &&
      !Check(hip::AllocateDevice(
                 &batch_logits_,
                 static_cast<std::size_t>(kBatchSessions) *
                     std::min(kDecodeRows, options_.max_logit_rows) *
                     c.vocab_size * sizeof(float)),
             error))
    return false;
  if (batch_controls_ == nullptr &&
      !Check(host_allocations_.Allocate(
                 &batch_controls_, kBatchSessions * sizeof(Session::Control)),
             error))
    return false;
  if (has_mtp() && batch_candidates_host_ == nullptr) {
    if (!Check(host_allocations_.Allocate(
                   &batch_candidates_host_,
                   kBatchSessions * sizeof(MtpCandidateLogits)),
               error))
      return false;
    for (std::uint32_t i = 0; i < kBatchSessions; ++i)
      std::construct_at(batch_candidates_host_ + i);
  }
  // Mapped GDN descriptors of a multi-session batch (ForwardBatchImpl).
  if (c.ssm_head_dim == 128 && c.ssm_conv_kernel == 4) {
    const std::size_t bytes =
        std::size_t{c.num_layers} * kBatchSessions * sizeof(GdnBatchItem);
    if ((batch_gdn_host_ == nullptr &&
         !Check(host_allocations_.Allocate(&batch_gdn_host_, bytes,
                                           hipHostMallocMapped),
                error)) ||
        (batch_gdn_ == nullptr &&
         !Check(hipHostGetDevicePointer(reinterpret_cast<void**>(&batch_gdn_),
                                        batch_gdn_host_, 0),
                error)))
      return false;
  }
  return true;
}

bool Executor::ReserveDecodeScratch(std::string* error) const {
  const auto rows = max_copy_rows();
  if (AllocateBatch(error) &&
      (rows <= kWideSegmentRows ||
       EnsureWideSegments((rows + kWideSegmentRows - 1) / kWideSegmentRows - 1,
                          error)))
    return true;
  // The caller continues with lazy allocation; a failed allocation must not
  // leave a sticky error for the next launch check.
  (void)hipGetLastError();
  return false;
}

bool Executor::HcMixBatch(const DeviceMixer& m, const float* res, bool normed,
                          float* mixed, float* inject, std::uint32_t rows,
                          std::string* error) const {
  const auto& c = config();
  handoff_.xn_half = false;
  // The batched route rewrites mixed (and xn unless CombineBatch normed it,
  // leaving its Q8_1 rows ready) unfused (upstream #1321).
  staging_.mixed_q8_ready = {};
  staging_.exl3_rotated = {};
  // xn's Q8_1 rows are this xn's only when this pass's CombineBatch wrote
  // them and nothing rewrote xn since (handoff_.xn_q8_combined).
  const bool combined = std::exchange(handoff_.xn_q8_combined, false);
  if (!normed || !combined) {
    staging_.xn_q8_ready = {};
    if (staging_.q8t_src == s_.xn)
      staging_.q8t_src = nullptr;
  }
  if (!normed) {
    staging_.q8t_src = nullptr;
    RmsNormRows(res, m.norm.f32(), s_.xn, rows, c.HcDim(), c.hc_count,
                c.rms_eps, stream_);
  }
  // The epilogues below also write the Q8_1 rows the following Q8_0
  // projections read, byte-identical to qfn_mmq_quantize_q8_1: the HC up
  // projection's whenever it is Q8_0 (GGUF, and EXL3's q8/calibrated
  // mixers, as HcMix does), mixed's for GGUF only (an EXL3 model's
  // projections of mixed read FP32 or rotated rows).
  const auto q8t_fits = [&](std::uint32_t cols) {
    const auto padded = (rows + kDecodeRows - 1) / kDecodeRows * kDecodeRows;
    return qfn_mmq_q8_1_bytes(padded, static_cast<int>(cols)) <=
           Q8TiledBytes(scratch_rows_, model_->max_q8_cols());
  };
  const bool fused_down =
      format_.decode_mixer_copies && m.down.type == core::GgmlType::kF16 &&
      route::HcDownDeepF16(c.hc_count, c.hc_low_rank, m.down.rows, m.down.cols);
  // An EXL3 model's down reads the Q8_0 copy the single-request route uses.
  const bool q8_down = format_.decode_mixer_copies && !m.down_q8.empty();
  const float scale = 1.0F / static_cast<float>(c.hc_count);
  bool up_done = false;
  if (fused_down && !q8_down) {
    HcDownSiluF16(m.down.data, s_.xn, s_.lo, rows, stream_, m.down.rows,
                  m.down.cols);
  } else {
    if (!DenseBatch(q8_down ? m.down_q8 : m.down, s_.xn, s_.lo, rows, error))
      return false;
    const std::uint32_t lo_q8_cols = static_cast<std::uint32_t>(
        qfn_mmq_q8_1_bytes(1, static_cast<int>(c.hc_low_rank)) / 36 * 32);
    if (m.up.type == core::GgmlType::kQ8_0 && m.up.cols == c.hc_low_rank) {
      if (rows <= kDecodeRows &&
          SiluScaleQ8_1(s_.lo, scale, rows, c.hc_low_rank, lo_q8_cols,
                        s_.lo_q8_1, stream_)) {
        if (!Dense(m.up, Q8Input{s_.lo, s_.lo_q8_1, rows, c.hc_low_rank},
                   s_.hc_gate, error))
          return false;
        up_done = true;
      } else if (rows > kDecodeRows && q8t_fits(c.hc_low_rank) &&
                 SiluScaleQ8_1(s_.lo, scale, rows, c.hc_low_rank, lo_q8_cols,
                               s_.x_q8t, stream_)) {
        staging_.q8t_src = s_.lo;
        staging_.q8t_rows = rows;
        staging_.q8t_cols = c.hc_low_rank;
        staging_.q8t_tiled = false;
        if (!DenseBatch(m.up, s_.lo, s_.hc_gate, rows, error))
          return false;
        up_done = true;
      }
    }
    if (!up_done)
      SiluScale(s_.lo, scale, std::size_t{rows} * c.hc_low_rank, stream_);
  }
  if (!up_done && !DenseBatch(m.up, s_.lo, s_.hc_gate, rows, error))
    return false;
  const bool fused_inject = inject != nullptr && !m.inject.empty() &&
                            m.inject.type == core::GgmlType::kF32;
  const bool separate_inject =
      inject != nullptr && !m.inject.empty() && !fused_inject;
  staging_.q8t_src = nullptr;
  staging_.half_src = nullptr;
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
  HcMixEpilogue(s_.xn, s_.hc_gate, fused_inject ? m.inject.f32() : nullptr,
                mixed, inject, rows, c.hidden_size, c.hc_count, stream_,
                mixed_q8);
  if (mixed_q8 == s_.mixed_q8_1) {
    staging_.mixed_q8_ready = {mixed, s_.mixed_q8_1, rows, c.hidden_size};
  } else if (mixed_q8 == s_.x_q8t) {
    staging_.q8t_src = mixed;
    staging_.q8t_rows = rows;
    staging_.q8t_cols = c.hidden_size;
    staging_.q8t_tiled = false;
  }
  handoff_.inject_parts = fused_inject ? HcInjectParts(c.hidden_size) : 1;
  if (separate_inject) {
    if (!DenseBatch(m.inject, s_.xn, inject, rows, error))
      return false;
  }
  return true;
}

void Executor::CombineBatch(float* res, const float* gamma,
                            std::uint32_t rows) const {
  const auto& c = config();
  DropReadyQ8();
  staging_.q8t_src = nullptr;
  handoff_.xn_q8_combined = false;
  // The combine also writes xn's Q8_1 rows for the next mixer's Q8_0 down
  // projection (upstream #1321): GGUF, and EXL3 when every trunk mixer has
  // its Q8_0 down copy (hc_down_q8_, which HcMixBatch then reads). The same
  // kernel as HcCombine's decode one, so xn keeps its bits.
  if (gamma != nullptr && (format_.batch_q8_rows || hc_down_q8_) &&
      UnpaddedQ8(c.HcDim())) {
    if (rows <= kDecodeRows &&
        HcCombineQ8_1(res, s_.block_out, s_.inject, handoff_.inject_parts,
                      gamma, s_.xn, s_.xn_q8_1, rows, c.hidden_size, c.hc_count,
                      c.rms_eps, stream_)) {
      staging_.xn_q8_ready = {s_.xn, s_.xn_q8_1, rows, c.HcDim()};
      handoff_.xn_q8_combined = true;
      return;
    }
    const auto padded = (rows + kDecodeRows - 1) / kDecodeRows * kDecodeRows;
    if (rows > kDecodeRows &&
        qfn_mmq_q8_1_bytes(padded, static_cast<int>(c.HcDim())) <=
            Q8TiledBytes(scratch_rows_, model_->max_q8_cols()) &&
        HcCombineQ8_1(res, s_.block_out, s_.inject, handoff_.inject_parts,
                      gamma, s_.xn, s_.x_q8t, rows, c.hidden_size, c.hc_count,
                      c.rms_eps, stream_)) {
      staging_.q8t_src = s_.xn;
      staging_.q8t_rows = rows;
      staging_.q8t_cols = c.HcDim();
      staging_.q8t_tiled = false;
      handoff_.xn_q8_combined = true;
      return;
    }
  }
  HcCombine(res, s_.block_out, s_.inject, handoff_.inject_parts, gamma, s_.xn,
            rows, c.hidden_size, c.hc_count, c.rms_eps, stream_, true);
}

bool Executor::MtpForwardBatch(std::span<const MtpBatchItem> items,
                               std::string* error) const {
  DiagnosticPhase diagnostic(
      *this,
      diagnostics_active_ &&
              std::ranges::all_of(
                  items, [](const auto& item) { return item.hidden_row >= 0; })
          ? DiagnosticStage::kCatchUp
          : DiagnosticStage::kDraft);
  const Config& c = config();
  DropReadyQ8();
  if (!has_mtp() || items.empty() || items.size() > kBatchSessions) {
    return Fail(error, "invalid MTP body batch");
  }
  std::array<std::uint32_t, kBatchSessions> offsets{};
  std::array<std::uint32_t, kBatchSessions> final_rows{};
  std::uint32_t rows = 0;
  for (std::size_t i = 0; i < items.size(); ++i) {
    const auto& item = items[i];
    const auto n = item.tokens.size();
    if (item.session == nullptr || item.session->owner_ != this ||
        !item.session->mtp_enabled_ || n == 0 || n > kDecodeRows ||
        (item.hidden_row < 0 &&
         (n != 1 || !item.session->mtp_.residual_valid || item.kv_only)) ||
        (item.hidden_row >= 0 &&
         static_cast<std::uint32_t>(item.hidden_row) + n >
             options_.max_speculative) ||
        item.session->mtp_.position + n > item.session->max_context_) {
      return Fail(error, "invalid MTP body request");
    }
    for (std::size_t j = 0; j < i; ++j) {
      if (items[j].session == item.session)
        return Fail(error, "MTP body requests must be independent");
    }
    for (const auto token : item.tokens) {
      if (token < 0 || static_cast<std::uint32_t>(token) >= c.vocab_size)
        return Fail(error, "MTP token out of range");
    }
    offsets[i] = rows;
    rows += n;
    final_rows[i] = rows - 1;
  }
  if (rows > scratch_rows_)
    return Fail(error, "MTP body batch exceeds executor capacity");
  const auto& l = model_->mtp();
  const bool kv_route = !l.attn_qkv.empty() ||
                        (l.attn_k.exl3 != nullptr && l.attn_v.exl3 != nullptr);
  const auto kv_only_items = static_cast<std::size_t>(std::ranges::count_if(
      items, [](const auto& item) { return item.kv_only; }));
  if (kv_only_items >= 2 && kv_only_items != items.size())
    mixed_kv_only_cohorts_.fetch_add(1, std::memory_order_relaxed);
  if (kv_route && kv_only_items != 0 && kv_only_items != items.size()) {
    // A session catching up only its draft KV takes the KV-only route
    // whatever its peers do, so its rows match a step it runs alone. The
    // mixed cohort runs as two sub-batches; each synchronizes its stream
    // before the next reuses the pinned token and control buffers.
    std::array<MtpBatchItem, kBatchSessions> split{};
    std::ranges::partition_copy(items, split.begin(),
                                split.begin() + kv_only_items,
                                [](const auto& item) { return item.kv_only; });
    return MtpForwardBatch(std::span(split.data(), kv_only_items), error) &&
           MtpForwardBatch(std::span(split.data() + kv_only_items,
                                     items.size() - kv_only_items),
                           error);
  }
  if (!AnyActive(items))
    return true;
  if (items.size() == 1) {
    const auto& item = items.front();
    return MtpForward(*item.session, item.tokens, item.hidden_row,
                      {.kv_only = item.kv_only}, error);
  }
  for (const auto& item : items) {
    auto& session = *item.session;
    if (!session.Cancelled()) {
      const auto end = session.mtp_.position +
                       static_cast<std::uint32_t>(item.tokens.size());
      session.EnsureKvRows(end);
      if (!session.continuation_hooks_)
        continue;
      session.continuation_hooks_->BeforeWrite(
          true, session.mtp_.position, end, session.mtp_.blocks,
          PooledBlocksAt(c, end, session.mtp_.blocks).after);
    }
  }
  for (const auto& item : items)
    if (!item.session->Cancelled())
      item.session->PreserveSnapshots(item.session->position_,
                                      item.session->mtp_.position);
  if (!AllocateBatch(error)) {
    return false;
  }
  for (std::size_t i = 0; i < items.size(); ++i) {
    const auto& item = items[i];
    const auto& session = *item.session;
    batch_controls_[i] = {session.position_, session.blocks_,
                          session.mtp_.position, item.hidden_row,
                          session.mtp_.blocks};
    std::copy(item.tokens.begin(), item.tokens.end(),
              tokens_host_ + offsets[i]);
  }
  const Scratch base = s_;
  // A mixed cohort was split above, so every row shares one route.
  const bool cache_only = kv_route && kv_only_items == items.size();
  const auto body = [&]() {
    ResetPassState();  // nothing an earlier (cancelled) pass left applies
    if (!AnyActive(items))
      return true;
    // Each session's LoRA hooks over its rows of the MTP block.
    std::array<LoraPassSpan, kBatchSessions> lora_spans{};
    for (std::size_t i = 0; i < items.size(); ++i)
      lora_spans[i] = {
          offsets[i] + static_cast<std::uint32_t>(items[i].tokens.size()),
          items[i].session};
    const LoraPassScope lora_scope(*this,
                                   std::span(lora_spans.data(), items.size()));
    if (!Check(hipMemcpyAsync(base.tokens, tokens_host_,
                              rows * sizeof(std::int32_t),
                              hipMemcpyHostToDevice, stream_),
               error))
      return false;
    EmbedTokens(model_->token_embd().data,
                EmbeddingType(model_->token_embd().type), base.tokens,
                base.mtp_embd, rows, c.hidden_size, 1, stream_);
    RmsNormRows(base.mtp_embd, l.nextn_enorm.f32(), base.mtp_embd, rows,
                c.hidden_size, 1, c.rms_eps, stream_);
    for (std::size_t i = 0; i < items.size(); ++i) {
      auto& session = *items[i].session;
      const auto n = static_cast<std::uint32_t>(items[i].tokens.size());
      UseScratch(RowScratch(base, offsets[i]));
      if (!Check(hipMemcpyAsync(session.control_, batch_controls_ + i,
                                sizeof(Session::Control), hipMemcpyHostToDevice,
                                stream_),
                 error))
        return false;
      MtpHidden(session.mtp_.target_hidden, session.mtp_.h,
                &session.control_->hidden_row, s_.mtp_h, n, c.HcDim(), stream_);
    }
    RmsNormRows(base.mtp_h, l.nextn_hnorm.f32(), base.mtp_h, rows, c.HcDim(), 1,
                c.rms_eps, stream_);
    UseScratch(base);
    // Persistent draft KV uses the same projections for every prompt split,
    // catch-up length and number of independent sessions.
    if (!DenseBatch(l.nextn_fc_embedding, base.mtp_embd, base.mtp_eproj, rows,
                    error) ||
        !DenseBatch(l.nextn_fc_hidden, base.mtp_h, base.mtp_res,
                    rows * c.hc_count, error))
      return false;
    MtpAddEmbedding(base.mtp_eproj, base.mtp_res, rows, c.hidden_size,
                    c.hc_count, stream_);
    if (!HcMixBatch(l.hc_attn, base.mtp_res, false, base.mixed,
                    cache_only ? nullptr : base.inject, rows, error))
      return false;
    if (cache_only) {
      // A copy or ordinary target step needs only predictor KV. Batch the
      // same invariant projections, then stop before queries, attention,
      // the output projection and FFN whose residual would be discarded.
      if (!MtpKvProjection(l, base.mixed, rows, error) ||
          !DenseBatch(l.indexer_k, base.mixed, base.ik, rows, error))
        return false;
      for (std::size_t i = 0; i < items.size(); ++i) {
        auto& session = *items[i].session;
        if (!session.CheckCancellation(nullptr))
          continue;
        if (diagnostics_active_)
          cycle_diagnostics_.cache_only_rows += items[i].tokens.size();
        ++session.mutation_epoch_;
        session.mtp_.residual_valid = false;
        const auto n = static_cast<std::uint32_t>(items[i].tokens.size());
        auto view = RowScratch(base, offsets[i]);
        // Packed K/V has a narrower row stride than the full Q/gate/K/V
        // scratch; separate EXL3 K/V already use RowScratch's strides.
        view.qg = base.qg + std::size_t{offsets[i]} * 2 * c.AttentionKvDim();
        UseScratch(view);
        if (!StoreMtpKv(l, session, n, yarn_, error))
          return false;
        const auto pos = session.mtp_.position;
        StoreMtpIndexerRows(
            l, session, base.ik + std::size_t{offsets[i]} * c.indexer_head_dim,
            n, pos, PooledBlocksAt(c, pos + n, session.mtp_.blocks).pool);
      }
      return true;
    }
    if (!AttentionProjectionsBatch(l, base.mixed, base.qg, base.k, base.v, rows,
                                   error))
      return false;
    for (std::size_t i = 0; i < items.size(); ++i) {
      auto& session = *items[i].session;
      const auto n = static_cast<std::uint32_t>(items[i].tokens.size());
      auto view = RowScratch(base, offsets[i]);
      if (l.attn_qkv.empty())
        view.qg = base.qg + std::size_t{offsets[i]} * 2 * c.AttentionQDim();
      UseScratch(view);
      if (!session.CheckCancellation(nullptr)) {
        if (!Check(hipMemsetAsync(
                       s_.ctx, 0,
                       std::size_t{n} * c.AttentionQDim() * sizeof(float),
                       stream_),
                   error))
          return false;
        continue;
      }
      ++session.mutation_epoch_;
      session.mtp_.residual_valid = false;
      const LoraSessionScope lora_session(*this, session);
      Session::AttentionState attention;
      attention.rope = session.vision_input_.rope();
      attention.k_cache = session.mtp_.k_cache;
      attention.v_cache = session.mtp_.v_cache;
      attention.index_k = session.mtp_.index_k;
      attention.index_capacity = session.index_capacity_;
      attention.block_k = session.mtp_.block_k;
      attention.kv_blocks = session.mtp_.kv_blocks;
      const auto pooled =
          PooledBlocksAt(c, session.mtp_.position + n, session.mtp_.blocks);
      const bool sparse = pooled.sparse;
      const auto pool = pooled.pool;
      if (!Attention(l, attention, s_.mixed, s_.block_out, n,
                     &session.control_->mtp_position,
                     &session.control_->mtp_blocks, session.mtp_.position, pool,
                     session.max_context_, sparse, error, false, true, false))
        return false;
    }
    // Attention retains every catch-up KV row. Only each final residual
    // contributes to the next proposal, so compact those rows into idle
    // trunk scratch before the output projection and FFN. A one-row tail
    // in the original eight-row projection has different scalar rounding.
    const bool compact_tail = rows > kDecodeRows && rows % kDecodeRows != 1;
    Scratch tail = base;
    if (compact_tail) {
      tail.mtp_res = base.res;
      tail.ctx = base.qg;
      // Inject rows move down within their own buffer (rows only move to
      // lower indices, so the in-order copies never overwrite a pending
      // source). base.mtp_h aliases s_.xn, which the FFN combine writes
      // while its blocks still read the inject partials.
      tail.inject = base.inject;
      for (std::size_t i = 0; i < items.size(); ++i) {
        const auto r = final_rows[i];
        const auto copy = [&](float* dst, const float* src, std::size_t width) {
          if (dst + i * width == src + r * width)
            return true;  // the row is already in place
          return Check(hipMemcpyAsync(dst + i * width, src + r * width,
                                      width * sizeof(float),
                                      hipMemcpyDeviceToDevice, stream_),
                       error);
        };
        if (!copy(tail.mtp_res, base.mtp_res, c.HcDim()) ||
            !copy(tail.ctx, base.ctx, c.AttentionQDim()) ||
            !copy(tail.inject, base.inject, c.hc_count * handoff_.inject_parts))
          return false;
      }
    }
    const auto tail_rows =
        compact_tail ? static_cast<std::uint32_t>(items.size()) : rows;
    // The compacted tail holds one row per session.
    std::optional<LoraPassScope> lora_tail;
    if (compact_tail) {
      for (std::size_t i = 0; i < items.size(); ++i)
        lora_spans[i].first = static_cast<std::uint32_t>(i + 1);
      lora_tail.emplace(*this, std::span(lora_spans.data(), items.size()));
    }
    UseScratch(tail);
    if (!DenseBatch(l.attn_out, tail.ctx, tail.block_out, tail_rows, error))
      return false;
    CombineBatch(tail.mtp_res, l.hc_ffn.norm.f32(), tail_rows);
    if (!HcMixBatch(l.hc_ffn, tail.mtp_res, true, tail.mixed, tail.inject,
                    tail_rows, error))
      return false;
    if (!AnyActive(items))
      return true;
    if (!MoeBatch(l, tail.mixed, tail.block_out, tail_rows, error))
      return false;
    CombineBatch(tail.mtp_res, nullptr, tail_rows);
    for (std::size_t i = 0; i < items.size(); ++i) {
      if (!items[i].session->CheckCancellation(nullptr) || items[i].kv_only)
        continue;
      if (!Check(
              hipMemcpyAsync(
                  items[i].session->mtp_.h,
                  tail.mtp_res + (compact_tail ? i : final_rows[i]) * c.HcDim(),
                  c.HcDim() * sizeof(float), hipMemcpyDeviceToDevice, stream_),
              error))
        return false;
    }
    return true;
  };
  bool ok = false;
  try {
    ok = body();
  } catch (...) {
    (void)hipStreamSynchronize(stream_);
    UseScratch(base);
    throw;
  }
  const auto status = hipStreamSynchronize(stream_);
  UseScratch(base);
  if (!ok || !Check(status, error))
    return false;
  for (const auto& item : items) {
    if (item.session->Cancelled())
      continue;
    item.session->mtp_.position += item.tokens.size();
    if (diagnostics_active_ && item.hidden_row >= 0)
      cycle_diagnostics_.catch_up_rows += item.tokens.size();
    item.session->mtp_.residual_valid = !item.kv_only;
    item.session->mtp_.blocks = PooledBlocksAt(c, item.session->mtp_.position,
                                               item.session->mtp_.blocks)
                                    .after;
  }
  return true;
}

bool Executor::MtpHeads(std::span<const MtpHeadItem> items,
                        std::string* error) const {
  DiagnosticPhase diagnostic(*this, DiagnosticStage::kHead);
  selected_logits_ = nullptr;
  if (!has_mtp() || items.empty() || items.size() > kBatchSessions ||
      items.size() > scratch_rows_) {
    return Fail(error, "invalid MTP head batch");
  }
  for (std::size_t i = 0; i < items.size(); ++i) {
    const auto& item = items[i];
    if (item.session == nullptr || item.session->owner_ != this ||
        !item.session->mtp_enabled_ || item.session->mtp_.position == 0 ||
        !item.session->mtp_.residual_valid || item.output.kv_only ||
        item.output.trace != nullptr ||
        (item.output.token == nullptr && item.output.candidates == nullptr)) {
      return Fail(error, "invalid MTP head request");
    }
    for (std::size_t j = 0; j < i; ++j) {
      if (items[j].session == item.session) {
        return Fail(error, "MTP head requests must be independent");
      }
    }
  }
  const auto& head = model_->mtp().nextn_head;
  if (!AnyActive(items))
    return true;
  if (items.size() == 1) {
    for (const auto& item : items) {
      if (!item.session->CheckCancellation(nullptr))
        continue;
      if (!MtpHead(*item.session, head, item.session->mtp_.h,
                   item.output.token != nullptr,
                   item.output.candidates != nullptr,
                   UseDraftSubset(*item.session, item.output.draft_subset)
                       ? item.session
                       : nullptr,
                   error) ||
          !Check(hipStreamSynchronize(stream_), error)) {
        return false;
      }
      if (item.output.token != nullptr)
        *item.output.token = *mtp_token_host_;
      if (item.output.candidates != nullptr)
        *item.output.candidates = *mtp_candidates_host_;
    }
    return true;
  }
  if (!AllocateBatch(error)) {
    return false;
  }
  const auto n = static_cast<std::uint32_t>(items.size());
  // Each request keeps the head it chose. A small-head row's logits are the
  // prefix rows then the table rows, kSmall wide. When every row reads the
  // small head they go through one projection over the shared prefix, then
  // one over each request's own table. A mixed batch reads the full head
  // anyway, so all rows go through it once (main's cost) and each small-head
  // row gathers its table rows from its own full logits.
  const auto& prefix_head = model_->draft_output();
  const auto& full_head = model_->output();
  const std::size_t vocab = full_head.rows;
  const std::size_t prefix = prefix_head.rows;
  const std::size_t kSmall = prefix + kMtpDraftExtraRows;
  std::array<std::uint32_t, kBatchSessions> slot{};
  std::uint32_t subset_rows = 0;
  for (std::uint32_t i = 0; i < n; ++i)
    subset_rows +=
        UseDraftSubset(*items[i].session, items[i].output.draft_subset);
  // The prefix projection lands in the buffer's tail, then moves to its rows.
  if (subset_rows != 0 &&
      subset_rows * (kSmall + prefix) + (n - subset_rows) * vocab >
          kBatchSessions * vocab)
    subset_rows = 0;
  const bool mixed = subset_rows != 0 && subset_rows != n;
  for (std::uint32_t i = 0, a = 0, b = subset_rows; i < n; ++i)
    slot[i] = subset_rows != 0 && UseDraftSubset(*items[i].session,
                                                 items[i].output.draft_subset)
                  ? a++
                  : b++;
  const auto rows_of = [&](std::uint32_t i) {
    return static_cast<std::uint32_t>(
        slot[i] < subset_rows ? kSmall : config().GenerationVocabSize());
  };
  const auto logits_of = [&](std::uint32_t i) {
    if (mixed)
      return batch_logits_ + slot[i] * vocab;
    return slot[i] < subset_rows ? batch_logits_ + slot[i] * kSmall
                                 : batch_logits_ + subset_rows * kSmall +
                                       (slot[i] - subset_rows) * vocab;
  };
  if (diagnostics_active_ && full_head.exl3 != nullptr &&
      (mixed || subset_rows == 0))
    cycle_diagnostics_.head_segments += (vocab + 127) / 128;
  // A mixed batch's sampled rows score their prefix from the 4-bit copy as
  // they would alone, so seeded output does not depend on batch occupancy.
  // Greedy rows keep the gathered full-head rows (their text is verified):
  // a per-row copy projection would cost a 142 MB read each. Batched heads
  // never read the sketch.
  const auto Q4kDraftRow = [&](const MtpHeadItem& item) {
    return model_->has_draft_copy() && item.output.token == nullptr;
  };
  const Scratch base = s_;
  const auto body = [&]() {
    ResetPassState();  // nothing an earlier (cancelled) pass left applies
    if (!AnyActive(items))
      return true;
    for (std::uint32_t i = 0; i < n; ++i) {
      RmsNormRows(items[i].session->mtp_.h, head.norm.f32(),
                  base.xn + std::size_t{slot[i]} * config().HcDim(), 1,
                  config().HcDim(), config().hc_count, config().rms_eps,
                  stream_);
    }
    UseScratch(base);
    // xn was just written here, not by a combine: no Q8_1 rows of it exist.
    staging_.xn_q8_ready = {};
    handoff_.xn_q8_combined = false;
    if (!HcMixBatch(head, nullptr, true, base.mixed, nullptr, n, error))
      return false;
    if (!AnyActive(items))
      return true;
    static_assert(kMtpDraftExtraRows <= 1024, "GatherDraftLogits is one block");
    if (mixed) {
      if (!DenseBatch(full_head, base.mixed, batch_logits_, n, error))
        return false;
      for (std::uint32_t i = 0; i < n; ++i) {
        if (slot[i] >= subset_rows)
          continue;
        GatherDraftLogits(logits_of(i), items[i].session->mtp_.draft_ids,
                          static_cast<std::uint32_t>(prefix),
                          kMtpDraftExtraRows, stream_);
        // A sampled row scores its prefix from the 4-bit copy, as it would
        // alone, so seeded output does not depend on batch occupancy.
        if (Q4kDraftRow(items[i]) &&
            !DraftPrefixQ4K(
                base.mixed + std::size_t{slot[i]} * config().hidden_size,
                logits_of(i), error))
          return false;
      }
    } else if (subset_rows != 0 && full_head.exl3 != nullptr) {
      for (std::uint32_t i = 0; i < n; ++i)
        if (!DraftLogits(
                *items[i].session,
                base.mixed + std::size_t{slot[i]} * config().hidden_size,
                logits_of(i), error, Q4kDraftRow(items[i])))
          return false;
    } else if (subset_rows != 0) {
      float* staged = batch_logits_ + kBatchSessions * vocab -
                      std::size_t{subset_rows} * prefix;
      // A Q8_0 head's rows read its copy in one launch (each row's logits
      // are its isolated DraftPrefixQ4K's: a batch member matches its
      // isolated session), else the head's own prefix rows. Five to eight
      // rows run as two 4-token planes of the copy.
      static_assert(kBatchSessions <= Scratch::kDraftHeadRows);
      if (!(model_->has_draft_copy()
                ? DraftPrefixQ4K(base.mixed, staged, error, subset_rows)
                : DenseBatch(prefix_head, base.mixed, staged, subset_rows,
                             error)) ||
          !Check(
              hipMemcpy2DAsync(batch_logits_, kSmall * sizeof(float), staged,
                               prefix * sizeof(float), prefix * sizeof(float),
                               subset_rows, hipMemcpyDeviceToDevice, stream_),
              error))
        return false;
      for (std::uint32_t i = 0; i < n; ++i) {
        if (slot[i] >= subset_rows)
          continue;
        const Session& session = *items[i].session;
        if (!Dense(DraftTable(session),
                   base.mixed + std::size_t{slot[i]} * full_head.cols,
                   logits_of(i) + prefix, 1, error))
          return false;
        MaskDraftLogits(logits_of(i) + prefix, session.mtp_.draft_ids,
                        kMtpDraftExtraRows, stream_);
      }
    }
    if (subset_rows == 0 &&
        !DenseBatch(full_head, base.mixed, batch_logits_, n, error))
      return false;
    // Each row's LoRA head delta on its final layout (a small-head row:
    // prefix then table columns). DraftLogits already added it to the
    // EXL3 small-head rows.
    const bool head_lora_done =
        !mixed && subset_rows != 0 && full_head.exl3 != nullptr;
    for (std::uint32_t i = 0; !head_lora_done && i < n; ++i) {
      const Session& session = *items[i].session;
      const float* x = base.mixed + std::size_t{slot[i]} * config().hidden_size;
      if (!(slot[i] < subset_rows
                ? DraftHeadLora(session, x, logits_of(i), error)
                : HeadLora(session, x, logits_of(i), 1, error)))
        return false;
    }
    for (std::uint32_t i = 0; i < n; ++i) {
      if (!items[i].session->CheckCancellation(nullptr))
        continue;
      const auto rows = rows_of(i);
      const std::int32_t* table =
          slot[i] < subset_rows ? items[i].session->mtp_.draft_ids : nullptr;
      const auto count = std::min<std::size_t>(rows, kMtpCandidates);
      if (items[i].output.candidates == nullptr) {
        Argmax(logits_of(i), s_.mtp_argmax, s_.mtp_token, 1, rows, stream_);
        if (table != nullptr)
          RemapDraftIds(reinterpret_cast<std::uint32_t*>(s_.mtp_token), 1,
                        static_cast<std::uint32_t>(prefix), table,
                        kMtpDraftExtraRows, stream_);
        if (!Check(hipMemcpyAsync(batch_candidates_host_[i].ids.data(),
                                  s_.mtp_token, sizeof(std::int32_t),
                                  hipMemcpyDeviceToHost, stream_),
                   error))
          return false;
        continue;
      }
      MtpTopCandidates(logits_of(i), s_.mtp_ids, s_.mtp_scratch_ids,
                       s_.mtp_scores, rows, stream_);
      if (table != nullptr)
        RemapDraftIds(s_.mtp_ids, static_cast<std::uint32_t>(count),
                      static_cast<std::uint32_t>(prefix), table,
                      kMtpDraftExtraRows, stream_);
      if (!Check(hipMemcpyAsync(batch_candidates_host_ + i, s_.mtp_ids,
                                offsetof(MtpCandidateLogits, logits) +
                                    count * sizeof(float),
                                hipMemcpyDeviceToHost, stream_),
                 error)) {
        return false;
      }
      batch_candidates_host_[i].size = count;
    }
    return true;
  };
  bool ok = false;
  try {
    ok = body();
  } catch (...) {
    (void)hipStreamSynchronize(stream_);
    UseScratch(base);
    throw;
  }
  const auto status = hipStreamSynchronize(stream_);
  UseScratch(base);
  if (!ok || !Check(status, error))
    return false;
  for (std::size_t i = 0; i < items.size(); ++i) {
    if (items[i].session->Cancelled())
      continue;
    if (items[i].output.token != nullptr)
      *items[i].output.token = batch_candidates_host_[i].ids[0];
    if (items[i].output.candidates != nullptr)
      *items[i].output.candidates = batch_candidates_host_[i];
  }
  return true;
}

bool Executor::QuantizeBatch(const float* x, std::uint32_t rows,
                             std::uint32_t cols, std::string* error) const {
  // An epilogue (or the previous projection of the same rows) already wrote
  // these Q8_1 rows to x_q8t.
  if (staging_.q8t_src == x && staging_.q8t_rows == rows &&
      staging_.q8t_cols == cols && !staging_.q8t_tiled)
    return true;
  // Quantize once for all independent rows. The prefill staging allocation
  // is idle during batch decoding; borrow it without adding another buffer.
  const auto padded = (rows + kDecodeRows - 1) / kDecodeRows * kDecodeRows;
  const auto bytes = qfn_mmq_q8_1_bytes(padded, cols);
  if (bytes > Q8TiledBytes(scratch_rows_, model_->max_q8_cols()))
    return Fail(error, "batched projection exceeds activation scratch");
  void* quantized = s_.x_q8t;
  staging_.q8t_src = nullptr;
  // No padding rows are cleared: every consumer reads only its `count`
  // rows (upstream #1321 dropped that memset).
  if (qfn_mmq_quantize_q8_1(x, quantized, rows, cols, stream_) != 0)
    return Fail(error, "batched activation quantization failed");
  staging_.q8t_src = x;
  staging_.q8t_rows = rows;
  staging_.q8t_cols = cols;
  staging_.q8t_tiled = false;
  return true;
}

bool Executor::DenseBatch(const DeviceTensor& w, const float* x, float* out,
                          std::uint32_t rows, std::string* error) const {
  const LoraNest nest(*this);
  return DenseBatchImpl(w, x, out, rows, error) &&
         LoraAfter(nest, w, x, out, rows, error);
}

bool Executor::DenseBatchImpl(const DeviceTensor& w, const float* x, float* out,
                              std::uint32_t rows, std::string* error) const {
  // A native Q6_K head: every width reads it (eight rows per launch), so a
  // row's logits do not depend on the batch occupancy.
  if (&w == &model_->output() && !model_->output_q6k().empty())
    return HeadQ6K(x, out, rows, error);
  if (w.exl3 != nullptr ||
      (format_.stable_projections && w.type != core::GgmlType::kQ8_0) ||
      rows <= kDecodeRows)
    return Dense(w, x, out, rows, error);
  if (w.type != core::GgmlType::kQ8_0) {
    SmallGemm(w.data, EmbeddingType(w.type), x, out, rows, w.rows, w.cols,
              stream_);
    return true;
  }
  if (!QuantizeBatch(x, rows, w.cols, error))
    return false;
  const auto project = [&](std::uint32_t first, std::uint32_t count) {
    const auto* input = static_cast<const std::uint8_t*>(s_.x_q8t) +
                        qfn_mmq_q8_1_bytes(first, w.cols);
    return qfn_mmq_q8_0_dense_vec_preq(
               w.data, nullptr, input,
               out + static_cast<std::size_t>(first) * w.rows, w.rows, count,
               w.cols, stream_) == 0 ||
           Fail(error, "batched Q8 projection failed");
  };
  if (route::HcDownMmqSpecial(w.rows, w.cols)) {
    const auto full = rows / kDecodeRows * kDecodeRows;
    return project(0, full) && (full == rows || project(full, rows - full));
  }
  // Three matrix tiles help 33–48 rows; four tiles cost more than two
  // 32-row launches. Small outputs with long K sweeps stay at eight.
  const auto chunk = route::WideBatchChunk(
      routes_.wide_batch, config().hidden_size, config().hc_low_rank,
      config().HcDim(), w.rows, w.cols, rows, kDecodeRows);
  if (chunk == 32 && rows >= 64) {
    const auto full = rows / 32 * 32;
    return project(0, full) && (full == rows || project(full, rows - full));
  }
  for (std::uint32_t r = 0; r < rows; r += chunk) {
    if (!project(r, std::min(chunk, rows - r)))
      return false;
  }
  return true;
}

bool Executor::AttentionProjectionsBatch(const DeviceLayer& l, const float* x,
                                         float* qg, float* k, float* v,
                                         std::uint32_t rows,
                                         std::string* error) const {
  if (!l.attn_qkv.empty())
    return DenseBatch(l.attn_qkv, x, qg, rows, error);
  if (l.attn_q.exl3 != nullptr)
    return Exl3Group({&l.attn_q, &l.attn_k, &l.attn_v}, {qg, k, v}, x, rows,
                     error);
  // Separate Q/gate has a shorter row stride than the stacked buffer; the
  // caller's views account for it.
  const LoraNest nest(*this);
  return DenseBatchImpl(l.attn_q, x, qg, rows, error) &&
         DenseBatchImpl(l.attn_k, x, k, rows, error) &&
         DenseBatchImpl(l.attn_v, x, v, rows, error) &&
         (!nest.outer || LoraAfterGroup({&l.attn_q, &l.attn_k, &l.attn_v},
                                        {qg, k, v}, x, rows, error));
}

bool Executor::GatedDenseBatch(const DeviceTensor& up, const DeviceTensor& gate,
                               const float* x, float* out, std::uint32_t rows,
                               std::string* error, bool fused) const {
  const Scratch base = s_;
  const bool q8 = fused && up.type == core::GgmlType::kQ8_0 &&
                  gate.type == core::GgmlType::kQ8_0 && up.rows == gate.rows &&
                  up.cols == gate.cols;
  if (q8 && !QuantizeBatch(x, rows, up.cols, error))
    return false;
  for (std::uint32_t r = 0; r < rows; r += kDecodeRows) {
    const auto n = std::min(kDecodeRows, rows - r);
    if (q8) {
      const auto* input = static_cast<const std::uint8_t*>(base.x_q8t) +
                          qfn_mmq_q8_1_bytes(r, up.cols);
      if (qfn_mmq_q8_0_dense_vec_preq(up.data, gate.data, input,
                                      out + std::size_t{r} * up.rows, up.rows,
                                      n, up.cols, stream_) != 0)
        return Fail(error, "batched gated Q8 projection failed");
    } else {
      UseScratch(RowScratch(base, r));
      const LoraRowScope lora_rows(*this, r);
      const bool ok =
          GatedDense(up, gate, x + std::size_t{r} * up.cols,
                     out + std::size_t{r} * up.rows, n, nullptr, error, fused);
      UseScratch(base);
      if (!ok)
        return false;
    }
  }
  return true;
}

bool Executor::MoeBatch(const DeviceLayer& l, const float* x, float* out,
                        std::uint32_t rows, std::string* error) const {
  // EXL3 retains the serial fused shared MLP (expf and its FP16 down
  // boundary). The generic batch path uses a separate __expf SwiGLU.
  if (l.ffn_gate_exps.exl3 != nullptr || rows <= kDecodeRows) {
    if (!Moe(l, x, out, rows, error))
      return false;
    // CombineBatch applies no deferred MoE epilogue, and UseScratch drops
    // one. Only the single-session path defers today (its Combine consumes
    // it); a route that defers here would silently lose block_out.
    if (handoff_.moe_pending || handoff_.moe_vec_pending ||
        handoff_.exl3_moe_pending.layer != nullptr)
      return Fail(error, "batched MoE left a deferred epilogue");
    return true;
  }
  const auto& c = config();
  const Scratch base = s_;
  if (!DenseBatch(l.router, x, base.router, rows, error))
    return false;
  RouterTopK(base.router, c.num_experts + 1, base.ids, base.weights, rows,
             c.num_experts, c.num_experts_used, stream_);
  if (!GatedDenseBatch(l.shexp_up, l.shexp_gate, x, base.shexp_up, rows, error,
                       LoraAllows(route::LoraFusedRoute::kSharedGatedQ8, l)) ||
      !DenseBatch(l.shexp_down, base.shexp_up, base.shexp_out, rows, error))
    return false;
  if (l.ffn_gate_exps.type == core::GgmlType::kQ4_K &&
      l.ffn_up_exps.type == core::GgmlType::kQ4_K &&
      LoraAllows(route::LoraFusedRoute::kRoutedFused, l)) {
    // Share expert weights across request boundaries while retaining the
    // scalar Q8 activation quantization and dot-product reduction.
    if (qfn_mmq_moe_gated_vec(static_cast<int>(l.ffn_gate_exps.type),
                              l.ffn_gate_exps.data, l.ffn_up_exps.data, x,
                              base.ids, base.gate_e, c.expert_ff, c.hidden_size,
                              rows, c.num_experts, c.num_experts_used,
                              stream_) != 0 ||
        qfn_mmq_moe_vec(
            static_cast<int>(l.ffn_down_exps.type), l.ffn_down_exps.data,
            base.gate_e, base.ids, base.down_e, c.hidden_size, c.expert_ff,
            rows * c.num_experts_used, c.num_experts, 1, stream_) != 0)
      return Fail(error, "batched routed vector projection failed");
    MoeEpilogue(base.down_e, base.weights, base.shexp_out,
                base.router + c.num_experts, c.num_experts + 1, out, rows,
                c.num_experts_used, c.hidden_size, stream_);
    return true;
  }
  for (std::uint32_t r = 0; r < rows; r += kDecodeRows) {
    UseScratch(RowScratch(base, r));
    const LoraRowScope lora_rows(*this, r);
    const bool ok = MoeExperts(l, x + std::size_t{r} * c.hidden_size,
                               out + std::size_t{r} * c.hidden_size,
                               std::min(kDecodeRows, rows - r), error);
    UseScratch(base);
    if (!ok)
      return false;
  }
  return true;
}

void Executor::AbliterateBatchOutput(std::span<const BatchItem> items,
                                     std::span<const std::uint32_t> offsets,
                                     float* output, std::uint32_t il, bool ffn,
                                     std::uint32_t rows) const {
  const Config& c = config();
  std::array<AbliterationSpan, kBatchSessions> spans{};
  for (std::size_t i = 0; i < items.size(); ++i)
    spans[i] = {offsets[i] + static_cast<std::uint32_t>(items[i].tokens.size()),
                AbliterationAt(*items[i].session, il, ffn).settings};
  AbliterateBatchRows(output, abliteration_directions_,
                      std::span(spans.data(), items.size()), il, ffn,
                      c.num_layers, rows, c.hidden_size, stream_);
  (void)AddBatchSites(items, offsets, output, il, (ffn ? c.num_layers : 0) + il,
                      rows, false);
}

std::array<bool, kBatchSessions> Executor::AddBatchSites(
    std::span<const BatchItem> items, std::span<const std::uint32_t> offsets,
    float* output, std::uint32_t layer, std::uint32_t site, std::uint32_t rows,
    bool residual) const {
  const Config& c = config();
  std::array<bool, kBatchSessions> added{};
  // One masked launch for every session's additive blocks at this site.
  static_assert(kMaxAdditiveProfiles <= kMaxAdditiveBlocks);
  std::array<AbliterationAddSpan, kBatchSessions> spans{};
  for (std::size_t i = 0; i < items.size(); ++i) {
    const auto [adds, mask] = SiteAdds(*items[i].session, site);
    spans[i] = {offsets[i] + static_cast<std::uint32_t>(items[i].tokens.size()),
                mask != 0 ? adds : nullptr, mask};
    added[i] = mask != 0;
  }
  AbliterationAddBatchRows(
      output, abliteration_directions_, std::span(spans.data(), items.size()),
      layer,
      residual               ? qwen::AbliterationPoint::kResidual
      : site >= c.num_layers ? qwen::AbliterationPoint::kMlp
                             : qwen::AbliterationPoint::kAttention,
      c.num_layers, rows, c.hidden_size, residual ? c.hc_count : 1, stream_);
  return added;
}

bool Executor::ForwardBatch(std::span<const BatchItem> items,
                            std::string* error) const {
  return ForwardBatchImpl(items, false, error);
}

bool Executor::ForwardWide(Session& session,
                           std::span<const std::int32_t> tokens,
                           std::string* error) const {
  const BatchItem item{&session, tokens, true};
  // A pass that fails, throws or is cancelled puts the session back where it
  // was (UndoWidePass): the bases ForwardBatchImpl takes before its first
  // layer restore every recurrent state and history it may have advanced;
  // positions only advance on success. Should the undo itself fail, the
  // layers' states are mixed (some at the end of their segments, some
  // untouched) and the session refuses commits and rollbacks until a reset
  // or restore (DropGdnChain).
  session.wide_pass_undone_ = false;
  wide_gdn_written_ = false;
  wide_bases_taken_ = false;
  wide_hidden_written_ = false;
  const std::uint64_t epoch = session.mutation_epoch_;
  const NgramHistory ngram = session.ngram_;
  const auto undo = [&](std::string* undo_error) {
    // Nothing of this pass touched the session before its batch began
    // (mutation_epoch_): what ran before (a pending batch's commit) stays.
    if (session.mutation_epoch_ == epoch ||
        UndoWidePass(session, ngram, undo_error)) {
      session.wide_pass_undone_ = true;
      return;
    }
    if (wide_gdn_written_) {
      const std::lock_guard lock(session.gdn_chain_mutex_);
      session.chain_broken_ = true;
    }
  };
  bool ok = false;
  try {
    ok = ForwardBatchImpl(std::span(&item, 1), true, error);
  } catch (...) {
    undo(nullptr);
    throw;
  }
  if (ok && !session.Cancelled())
    return true;
  std::string undo_error;
  undo(&undo_error);
  if (ok)  // cancelled: the pass skipped its remaining layers
    (void)session.CheckCancellation(error);
  else if (!session.wide_pass_undone_ && !undo_error.empty() &&
           error != nullptr)
    *error += "; " + undo_error;
  return false;
}

bool Executor::ForwardBatchImpl(std::span<const BatchItem> items, bool wide,
                                std::string* error) const {
  static_assert(kWideSegmentRows == kDecodeRows);
  DiagnosticPhase diagnostic(*this, DiagnosticStage::kTarget);
  selected_logits_ = nullptr;
  wide_rows_ = 0;
  dflash_tap_rows_ = 0;
  DropReadyQ8();
  const Config& c = config();
  if (items.empty() || items.size() > kBatchSessions ||
      (wide && items.size() != 1)) {
    return Fail(error, "decode batch must contain 1..8 sessions");
  }
  std::array<std::uint32_t, kBatchSessions> offsets{};
  std::array<bool, kBatchSessions> sparse{};
  std::array<std::uint32_t, kBatchSessions> complete{};
  std::uint32_t rows = 0;
  std::uint32_t max_tokens = 0;
  for (std::size_t i = 0; i < items.size(); ++i) {
    const auto& item = items[i];
    if (item.session == nullptr || item.session->owner_ != this ||
        item.tokens.empty() ||
        (wide ? item.tokens.size() > max_copy_rows() ||
                    item.tokens.size() <= kDecodeRows || !item.speculative ||
                    !item.session->mtp_enabled_
              : item.tokens.size() > kDecodeRows ||
                    item.tokens.size() > options_.max_logit_rows ||
                    (item.speculative &&
                     item.tokens.size() > options_.max_speculative)) ||
        item.session->position_ + item.tokens.size() >
            item.session->max_context_) {
      return Fail(error, "invalid session or chain in decode batch");
    }
    for (std::size_t j = 0; j < i; ++j) {
      if (items[j].session == item.session) {
        return Fail(error, "decode batch contains a duplicate session");
      }
    }
    for (const auto token : item.tokens) {
      if (token < 0 || static_cast<std::uint32_t>(token) >= c.vocab_size) {
        return Fail(error, "token out of range");
      }
    }
    offsets[i] = rows;
    rows += static_cast<std::uint32_t>(item.tokens.size());
    max_tokens =
        std::max(max_tokens, static_cast<std::uint32_t>(item.tokens.size()));
    const auto pooled =
        PooledBlocksAt(c,
                       item.session->position_ +
                           static_cast<std::uint32_t>(item.tokens.size()),
                       item.session->blocks_);
    sparse[i] = pooled.sparse;
    complete[i] = pooled.complete;
  }
  if (rows > scratch_rows_) {
    return Fail(error, "decode batch exceeds executor capacity");
  }
  if (!AnyActive(items))
    return true;
  // Each session's LoRA hooks over its rows of the batch.
  std::array<LoraPassSpan, kBatchSessions> lora_spans{};
  for (std::size_t i = 0; i < items.size(); ++i)
    lora_spans[i] = {
        offsets[i] + static_cast<std::uint32_t>(items[i].tokens.size()),
        items[i].session};
  const LoraPassScope lora_scope(*this,
                                 std::span(lora_spans.data(), items.size()));
  for (const auto& item : items) {
    auto& session = *item.session;
    if (!session.Cancelled()) {
      const auto end =
          session.position_ + static_cast<std::uint32_t>(item.tokens.size());
      session.EnsureKvRows(end);
      if (!session.continuation_hooks_)
        continue;
      session.continuation_hooks_->BeforeWrite(
          false, session.position_, end, session.blocks_,
          PooledBlocksAt(c, end, session.blocks_).after);
    }
  }
  // A chain stored below (MaterializeGdn on the stream) must be complete
  // before anything returns: a later reader of an emptied chain copies the
  // states on other streams.
  struct ChainDrain {
    hipStream_t stream;
    ~ChainDrain() { (void)hipStreamSynchronize(stream); }
  } chain_drain{stream_};
  for (const auto& item : items) {
    if (!item.session->Cancelled())
      item.session->PreserveSnapshots(item.session->position_,
                                      item.session->mtp_.position);
    // These passes read the recurrent states as they are: store a chain
    // first (GdnChainWords; ordered on the stream before the pass).
    if (!CommitPendingSpeculation(*item.session, error) ||
        !MaterializeGdn(*item.session, error, MaterializeOn::kStream) ||
        (item.speculative &&
         !EnsureRollback(
             *item.session,
             static_cast<std::uint32_t>(
                 std::min<std::size_t>(item.tokens.size(), kDecodeRows) - 1),
             error)))
      return false;
    if (item.session->kvarn_ && !item.session->Cancelled() &&
        !PlanKvarn(*item.session, item.session->position_,
                   static_cast<std::uint32_t>(item.tokens.size()), error))
      return false;
  }
  // A wide chain's later segments roll back through executor-owned rows.
  const auto segment_count =
      wide ? (static_cast<std::uint32_t>(items[0].tokens.size()) + kDecodeRows -
              1) /
                 kDecodeRows
           : 1U;
  if (wide) {
    auto& session = *items[0].session;
    if (session.ngram_snapshots_.size() < items[0].tokens.size() - 1)
      session.ngram_snapshots_.resize(items[0].tokens.size() - 1);
    if (!EnsureWideSegments(segment_count - 1, error))
      return false;
  }
  // Segments of one item: rows [offset, offset + count) start at position
  // `start` with `blocks` pooled indexer blocks, exactly as consecutive
  // verification passes of at most kDecodeRows would.
  struct Segment {
    std::uint32_t offset, count, start, blocks;
    bool sparse;
    std::uint32_t complete;
    const std::uint32_t* position;
    const std::uint32_t* first_block;
  };
  const auto segments_of = [&](std::size_t i) {
    std::array<Segment, kWideRows / kDecodeRows> out{};
    std::size_t used = 0;
    auto& session = *items[i].session;
    const auto n = static_cast<std::uint32_t>(items[i].tokens.size());
    if (!wide) {
      out[used++] = {offsets[i],
                     n,
                     session.position_,
                     session.blocks_,
                     sparse[i],
                     complete[i],
                     &session.control_->position,
                     &session.control_->blocks};
      return std::pair(out, used);
    }
    std::uint32_t blocks = session.blocks_;
    for (std::uint32_t first = 0, s = 0; first < n; first += kDecodeRows, ++s) {
      const auto count = std::min(kDecodeRows, n - first);
      const auto start = session.position_ + first;
      const auto end = start + count;
      const auto seg = PooledBlocksAt(c, end, blocks);
      const bool seg_sparse = seg.sparse;
      const auto seg_complete = seg.complete;
      auto* control = s == 0 ? session.control_ : wide_controls_ + s;
      out[used++] = {offsets[i] + first,
                     count,
                     start,
                     blocks,
                     seg_sparse,
                     seg_complete,
                     &control->position,
                     &control->blocks};
      if (seg_sparse)
        blocks = seg_complete;
    }
    return std::pair(out, used);
  };
  if (!AllocateBatch(error)) {
    return false;
  }
  const bool batch_gdn =
      items.size() > 1 && c.ssm_head_dim == 128 && c.ssm_conv_kernel == 4;
  if (ple_pending_ && !WaitPle(error)) {
    return false;
  }
  FinishPrefetch();
  batch_rows_ = 0;
  ngram_owners_.clear();
  for (std::size_t i = 0; i < items.size(); ++i) {
    const auto& item = items[i];
    auto& session = *item.session;
    ++session.mutation_epoch_;
    session.spec_base_ = session.position_;
    session.spec_tokens_ = item.speculative ? item.tokens.size() : 0;
    // The pending wide batch's rows are the executor's from here on, also
    // when the pass below fails (RollbackWide still owns them).
    if (wide)
      wide_owner_ = &session;
    batch_controls_[i] = {session.position_,     session.blocks_,
                          session.mtp_.position, -1,
                          session.mtp_.blocks,   {}};
    std::copy(item.tokens.begin(), item.tokens.end(),
              tokens_host_ + offsets[i]);
    if (c.ple_layer >= 0) {
      ngram_owners_.push_back(
          {item.tokens.size() * c.ple_heads, &session.ngram_counters_});
      for (std::size_t t = 0; t < item.tokens.size(); ++t) {
        HashNgramRows(
            c, session.ngram_, item.tokens.subspan(t, 1),
            std::span(host_rows_)
                .subspan((offsets[i] + t) * c.ple_heads, c.ple_heads));
        if (item.speculative && t + 1 < item.tokens.size()) {
          session.ngram_snapshots_[t] = session.ngram_;
        }
      }
    }
  }
  if (c.ple_layer >= 0) {
    if (ngram_ == nullptr ||
        !ngram_->StartRead(std::span(host_rows_).first(rows * c.ple_heads),
                           std::span(host_emb_, static_cast<std::size_t>(rows) *
                                                    c.PleEmbeddingDim()),
                           ngram_owners_)) {
      return Fail(error, "batched n-gram read could not start");
    }
    ple_pending_ = true;
  }

  const Scratch base = s_;
  // Detectors score every row of the batch when any session detects; each
  // detecting session keeps its own rows (as a single-session pass would).
  const bool detect = std::ranges::any_of(
      items, [&](const BatchItem& item) { return Detects(*item.session); });
  // Every exit restores the ordinary single-session scratch view. Enqueued
  // work is drained before a caller can reuse its pinned staging buffers.
  const auto body = [&]() -> bool {
    ResetPassState();  // nothing an earlier (cancelled) pass left applies
    if (!AnyActive(items))
      return true;
    for (std::size_t i = 0; i < items.size(); ++i) {
      if (!Check(hipMemcpyAsync(items[i].session->control_, batch_controls_ + i,
                                sizeof(Session::Control), hipMemcpyHostToDevice,
                                stream_),
                 error)) {
        return false;
      }
    }
    if (wide) {
      // The pre-pass recurrent states and histories, for RollbackWide and a
      // failed or cancelled pass (UndoWidePass): one launch (a state copy
      // and its history copy per layer), plus the PLE history.
      const auto& session = *items[0].session;
      const std::size_t conv_elems = c.ConvHistoryElements();
      GdnRestoreLayers bases;
      const bool fits =
          conv_elems <= std::numeric_limits<std::uint32_t>::max() &&
          GatherGdnLayers(session.linear_, bases,
                          [&](int i, std::size_t il, const auto& l) {
                            bases.state[i] = wide_base_[il];
                            bases.src[i] = l.state;
                            bases.conv[i] = wide_conv_base_[il];
                            bases.conv_src[i] = l.conv_state;
                          });
      if (!fits ||
          !RestoreGdnLayers(bases, options_.recurrent_state, 0, 1,
                            c.ssm_num_k_heads, c.ssm_num_v_heads,
                            static_cast<std::uint32_t>(conv_elems), stream_)) {
        for (std::size_t il = 0; il < session.linear_.size(); ++il) {
          const auto& l = session.linear_[il];
          if (l.state != nullptr &&
              (!Check(hipMemcpyAsync(wide_base_[il], l.state, GdnStateBytes(),
                                     hipMemcpyDeviceToDevice, stream_),
                      error) ||
               !Check(hipMemcpyAsync(wide_conv_base_[il], l.conv_state,
                                     conv_elems * sizeof(float),
                                     hipMemcpyDeviceToDevice, stream_),
                      error)))
            return false;
        }
      }
      if (!Check(hipGetLastError(), error) ||
          (session.ple_history_ != nullptr &&
           !Check(hipMemcpyAsync(wide_ple_base_, session.ple_history_,
                                 std::size_t{c.PleConvHistory()} * c.HcDim() *
                                     sizeof(float),
                                 hipMemcpyDeviceToDevice, stream_),
                  error)))
        return false;
      wide_bases_taken_ = true;
      // Later segments read their own positions; their controls stage in
      // the batch slots a single-session pass leaves unused.
      const auto [segs, count] = segments_of(0);
      for (std::size_t s = 1; s < count; ++s) {
        batch_controls_[s] = batch_controls_[0];
        batch_controls_[s].position = segs[s].start;
        batch_controls_[s].blocks = segs[s].blocks;
        if (!Check(hipMemcpyAsync(wide_controls_ + s, batch_controls_ + s,
                                  sizeof(Session::Control),
                                  hipMemcpyHostToDevice, stream_),
                   error))
          return false;
      }
    }
    if (!Check(hipMemcpyAsync(base.tokens, tokens_host_,
                              rows * sizeof(std::int32_t),
                              hipMemcpyHostToDevice, stream_),
               error)) {
      return false;
    }
    EmbedTokens(model_->token_embd().data,
                EmbeddingType(model_->token_embd().type), base.tokens, base.res,
                rows, c.hidden_size, c.hc_count, stream_);
    for (std::size_t i = 0; i < items.size(); ++i) {
      items[i].session->vision_input_.Inject(
          base.res + std::size_t{offsets[i]} * c.HcDim(),
          items[i].session->position_, items[i].tokens.size(), c.hidden_size,
          c.hc_count, stream_);
    }
    const auto& layers = model_->layers();
    bool normed = false;
    // Every row of a batch (at most kBatchSessions * kDecodeRows) fits the
    // tap buffer; sessions find theirs at their batch offset.
    const bool taps =
        dflash_taps_ != nullptr && rows <= options_.dflash_rows &&
        std::any_of(items.begin(), items.end(), [](const auto& item) {
          return item.session->dflash_taps_;
        });
    for (std::uint32_t il = 0; il < c.num_layers; ++il) {
      if (!AnyActive(items))
        return true;
      const auto& l = layers[il];
      if (c.IsPleLayer(il) && !WaitPle(error))
        return false;
      for (std::size_t i = 0; i < items.size(); ++i) {
        const auto& item = items[i];
        if (item.session->Cancelled() || !c.IsPleLayer(il))
          continue;
        auto& session = *item.session;
        const auto [segs, count] = segments_of(i);
        for (std::size_t s = 0; s < count; ++s) {
          UseScratch(RowScratch(base, segs[s].offset));
          bool ok = true;
          if (s == 0) {
            ok = Ple(l, session, segs[s].count, s_.res, item.speculative, error,
                     true);
          } else {
            // The segment starts from the history the previous one left;
            // keep it for a rollback to this segment's first row.
            auto& seg = wide_segments_[s - 1];
            if (!Check(hipMemcpyAsync(seg.ple_start, session.ple_history_,
                                      std::size_t{c.PleConvHistory()} *
                                          c.HcDim() * sizeof(float),
                                      hipMemcpyDeviceToDevice, stream_),
                       error))
              return false;
            std::swap(session.ple_snapshots_, seg.ple);
            ok = Ple(l, session, segs[s].count, s_.res, true, error, true);
            std::swap(session.ple_snapshots_, seg.ple);
          }
          if (!ok)
            return false;
        }
      }
      {
        // The combine that normed xn (last layer, no PLE in between) left
        // its Q8_1 rows in x_q8t; UseScratch(base) would drop that entry
        // although s_ already is base and xn is unchanged.
        const bool keep_xn = normed && handoff_.xn_q8_combined &&
                             !c.IsPleLayer(il) && staging_.q8t_src == base.xn &&
                             !staging_.q8t_tiled;
        const auto rows_q8 = staging_.q8t_rows;
        const auto cols_q8 = staging_.q8t_cols;
        UseScratch(base);
        if (keep_xn) {
          staging_.q8t_src = base.xn;
          staging_.q8t_rows = rows_q8;
          staging_.q8t_cols = cols_q8;
          staging_.q8t_tiled = false;
        }
      }
      if (!HcMixBatch(l.hc_attn, base.res, normed, base.mixed, base.inject,
                      rows, error))
        return false;
      if (l.linear) {
        const LoraNest nest(*this);
        const bool packed = !l.ssm_in.empty();
        if (packed) {
          if (!DenseBatchImpl(l.ssm_in, base.mixed, base.qkvz, rows, error))
            return false;
        } else if (l.ssm_qkv.exl3) {
          if (!Exl3Group({&l.ssm_qkv, &l.ssm_gate}, {base.qkv, base.z},
                         base.mixed, rows, error))
            return false;
        } else if (!DenseBatchImpl(l.ssm_qkv, base.mixed, base.qkv, rows,
                                   error) ||
                   !DenseBatchImpl(l.ssm_gate, base.mixed, base.z, rows, error))
          return false;
        if (!DenseBatchImpl(l.ssm_alpha_beta, base.mixed, base.alpha_beta, rows,
                            error) ||
            (nest.outer &&
             !LoraAfterGroup(
                 {&l.ssm_in, &l.ssm_qkv, &l.ssm_gate, &l.ssm_alpha_beta},
                 {packed ? base.qkvz : nullptr, packed ? nullptr : base.qkv,
                  packed ? nullptr : base.z, base.alpha_beta},
                 base.mixed, rows, error)))
          return false;
      } else if (!AttentionProjectionsBatch(l, base.mixed, base.qg, base.k,
                                            base.v, rows, error)) {
        return false;
      }
      std::uint32_t gdn_active = 0;
      for (std::size_t i = 0; i < items.size(); ++i) {
        const auto& item = items[i];
        auto& session = *item.session;
        const auto n = static_cast<std::uint32_t>(item.tokens.size());
        auto view = RowScratch(base, offsets[i]);
        if (!l.linear && l.attn_qkv.empty()) {
          view.qg = base.qg + static_cast<std::size_t>(offsets[i]) * 2 *
                                  c.AttentionQDim();
        }
        UseScratch(view);
        // Attention's own projections (the indexer) cover this session's
        // rows only.
        const LoraSessionScope lora_session(*this, session);
        if (!session.CheckCancellation(nullptr)) {
          auto* output = l.linear ? s_.gdn_out : s_.ctx;
          const auto width = l.linear ? c.SsmValueDim() : c.AttentionQDim();
          if (!Check(hipMemsetAsync(output, 0,
                                    std::size_t{n} * width * sizeof(float),
                                    stream_),
                     error))
            return false;
          continue;
        }
        if (l.linear && wide) {
          const auto [segs, count] = segments_of(i);
          const std::size_t conv_bytes =
              c.ConvHistoryElements() * sizeof(float);
          const auto& live = session.linear_[il];
          // Segment 0 reads the live state and stores its end to
          // wide_state_; middle segments run on wide_state_ in place; the
          // last reads wide_state_ and stores its end to the live state
          // (GdnChain::store/store_to), every segment also writing its
          // records. After the pass the live state holds all rows (a full
          // acceptance commits nothing), wide_state_ the last segment's
          // start, and wide_base_ (copied before the first layer) the state
          // before the pass: RollbackWide restores a shorter prefix from
          // those. FP16 state rounds once per segment boundary, as
          // consecutive verifications would; RollbackWide replays the same
          // chain.
          for (std::size_t s = 0; s < count; ++s) {
            UseScratch(RowScratch(base, segs[s].offset));
            auto state = live;
            if (s != 0) {
              // The live convolution history already holds the earlier
              // rows; keep it for a rollback to this segment's first row.
              auto& seg = wide_segments_[s - 1];
              if (!Check(hipMemcpyAsync(seg.conv_start[il], live.conv_state,
                                        conv_bytes, hipMemcpyDeviceToDevice,
                                        stream_),
                         error))
                return false;
              state.state = wide_state_[il];
              state.state_snapshots = seg.state[il];
              state.conv_snapshots = seg.conv[il];
            }
            struct StoreScope {
              const Executor& executor;
              ~StoreScope() {
                executor.gdn_store_records_ = false;
                executor.gdn_store_to_ = nullptr;
              }
            } store_scope{*this};
            wide_gdn_written_ = true;
            gdn_store_records_ = count > 1;
            gdn_store_to_ = count == 1      ? nullptr
                            : s == 0        ? wide_state_[il]
                            : s + 1 < count ? nullptr
                                            : live.state;
            if (!LinearAttention(l, state, s_.mixed, s_.block_out,
                                 segs[s].count, true, error, true, false))
              return false;
          }
        } else if (l.linear) {
          if (batch_gdn) {
            const auto& state = session.linear_[il];
            batch_gdn_host_[il * kBatchSessions + i] = {
                l.ssm_in.empty() ? view.qkv : view.qkvz,
                l.ssm_in.empty() ? view.z : view.qkvz + c.SsmConvChannels(),
                view.alpha_beta, state.conv_state,
                // Short convolution saves history in registers, so each
                // request needs only its own token rows of staging.
                base.conv_scratch +
                    std::size_t{offsets[i]} * c.SsmConvChannels(),
                view.qn, view.kn, view.gdn_raw, state.state, view.gdn_out,
                item.speculative ? state.state_snapshots : RollbackRows{},
                item.speculative ? state.conv_snapshots : RollbackRows{}, n};
            gdn_active |= 1U << i;
          } else if (!LinearAttention(l, session.linear_[il], s_.mixed,
                                      s_.block_out, n, item.speculative, error,
                                      true, false)) {
            return false;
          }
        } else if (wide) {
          const auto [segs, count] = segments_of(i);
          const auto& attention = session.attention_[il];
          for (std::size_t s = 0; s < count; ++s) {
            const auto& seg = segs[s];
            auto seg_view = RowScratch(base, seg.offset);
            if (l.attn_qkv.empty()) {
              seg_view.qg = base.qg + static_cast<std::size_t>(seg.offset) * 2 *
                                          c.AttentionQDim();
            }
            UseScratch(seg_view);
            const auto pool = seg.sparse && seg.complete > seg.blocks
                                  ? seg.complete - seg.blocks
                                  : 0;
            if (!Attention(l, session.attention_[il], s_.mixed, s_.block_out,
                           seg.count, seg.position, seg.first_block, seg.start,
                           pool, session.max_context_, seg.sparse, error, false,
                           true, false))
              return false;
            // A verification ending at a KVarN group end quantizes that
            // group before the next one reads it (FinishKvarn). Inside a
            // wide pass, do so for this layer before its next segment.
            const auto end = seg.start + seg.count;
            if (attention.kvarn_k != nullptr && s + 1 < count &&
                KvarnEndsGroup(end))
              KvarnQuantizeGroups(attention.kvarn_k, attention.kvarn_v, 0,
                                  attention.kvarn_records, 0,
                                  attention.kv_blocks, c.num_kv_heads, 1,
                                  (end >> hip::kKvarnGroupShift) - 1, 1,
                                  stream_, kKvarnRingRows, options_.kvarn_bits);
          }
        } else {
          const auto pool = sparse[i] && complete[i] > session.blocks_
                                ? complete[i] - session.blocks_
                                : 0;
          if (!Attention(l, session.attention_[il], s_.mixed, s_.block_out, n,
                         &session.control_->position, &session.control_->blocks,
                         session.position_, pool, session.max_context_,
                         sparse[i], error, false, true, false)) {
            return false;
          }
        }
      }
      if (l.linear && batch_gdn && gdn_active != 0) {
        const auto offset = il * kBatchSessions;
        if (!GatedDeltaNetBatch(
                batch_gdn_ + offset, items.size(), max_tokens, gdn_active,
                l.ssm_in.empty() ? c.SsmConvChannels() : l.ssm_in.rows,
                l.ssm_in.empty() ? c.SsmValueDim() : l.ssm_in.rows,
                l.ssm_conv1d.f32(), l.ssm_a.f32(), l.ssm_dt.f32(),
                l.ssm_norm.f32(), c.ssm_num_k_heads, c.ssm_num_v_heads,
                c.rms_eps, stream_, format_.stable_conv,
                options_.recurrent_state))
          return Fail(error, "batched GatedDeltaNet launch failed");
      }
      UseScratch(base);
      if (!DenseBatch(l.linear ? l.ssm_out : l.attn_out,
                      l.linear ? base.gdn_out : base.ctx, base.block_out, rows,
                      error)) {
        return false;
      }
      if (abliteration_directions_ != nullptr)
        AbliterateBatchOutput(items, offsets, base.block_out, il, false, rows);
      CombineBatch(base.res, l.hc_ffn.norm.f32(), rows);
      if (!HcMixBatch(l.hc_ffn, base.res, true, base.mixed, base.inject, rows,
                      error))
        return false;
      if (!MoeBatch(l, base.mixed, base.block_out, rows, error))
        return false;
      const float* next_norm =
          il + 1 < c.num_layers
              ? (c.IsPleLayer(il + 1) ? nullptr
                                      : layers[il + 1].hc_attn.norm.f32())
              : model_->hc_head().norm.f32();
      UseScratch(base);
      if (abliteration_directions_ != nullptr)
        AbliterateBatchOutput(items, offsets, base.block_out, il, true, rows);
      CombineBatch(base.res, next_norm, rows);
      normed = next_norm != nullptr;
      if (abliteration_directions_ != nullptr) {
        // Sessions with nonzero residual strengths project their post-layer
        // residual rows (every HC stream), then renormalize exactly those
        // rows for the next mixer; every other session keeps the norm the
        // combine wrote.
        std::array<AbliterationSpan, kBatchSessions> spans{};
        bool any = false;
        for (std::size_t i = 0; i < items.size(); ++i) {
          spans[i] = {
              offsets[i] + static_cast<std::uint32_t>(items[i].tokens.size()),
              ResidualAbliterationAt(*items[i].session, il)};
          any = any || spans[i].settings != nullptr;
        }
        if (any)
          AbliterateResidualBatchRows(base.res, abliteration_directions_,
                                      std::span(spans.data(), items.size()), il,
                                      c.num_layers, rows, c.hidden_size,
                                      c.hc_count, stream_);
        // Additive profiles (R5) add after the projection.
        const auto added = AddBatchSites(items, offsets, base.res, il,
                                         2 * c.num_layers + il, rows, true);
        std::array<bool, kBatchSessions> changed{};
        for (std::size_t i = 0; i < items.size(); ++i) {
          changed[i] = spans[i].settings != nullptr || added[i];
          any = any || changed[i];
        }
        if (any) {
          // The head normalizes the residual itself (unnormed HcMixBatch).
          const bool renorm = normed && il + 1 < c.num_layers;
          for (std::size_t i = 0; renorm && i < items.size(); ++i)
            if (changed[i])
              RmsNormRows(base.res + std::size_t{offsets[i]} * c.HcDim(),
                          next_norm,
                          base.xn + std::size_t{offsets[i]} * c.HcDim(),
                          static_cast<std::uint32_t>(items[i].tokens.size()),
                          c.HcDim(), c.hc_count, c.rms_eps, stream_);
          // The combine's Q8_1 rows of xn (or of the residual it normed)
          // are stale now: the next mixer quantizes the changed rows.
          staging_.xn_q8_ready = {};
          handoff_.xn_q8_combined = false;
          if (staging_.q8t_src == base.xn)
            staging_.q8t_src = nullptr;
        }
      }
      if (detect)
        ScoreDetectors(il, base.res, 0, rows);
      // Every row of a batch (at most kBatchSessions * kDecodeRows) fits the
      // tap buffer; sessions find theirs at their batch offset.
      if (taps) {
        ApplyPendingResidual();
        CaptureDFlashTaps(il, base.res, 0, rows);
      }
    }
    for (std::size_t i = 0; i < items.size(); ++i) {
      const auto n = static_cast<std::uint32_t>(items[i].tokens.size());
      UseScratch(RowScratch(base, offsets[i]));
      if (items[i].session->Cancelled() || !items[i].session->mtp_enabled_)
        continue;
      // No base keeps these rows: past here a failed wide pass cannot be
      // undone (UndoWidePass).
      wide_hidden_written_ = wide_hidden_written_ || wide;
      if (!Check(hipMemcpyAsync(
                     items[i].session->mtp_.target_hidden, s_.res,
                     static_cast<std::size_t>(n) * c.HcDim() * sizeof(float),
                     hipMemcpyDeviceToDevice, stream_),
                 error)) {
        return false;
      }
    }
    UseScratch(base);
    std::array<std::pair<std::uint32_t, const Session*>, kBatchSessions>
        lora_rows{};
    for (std::size_t i = 0; i < items.size(); ++i)
      lora_rows[i] = {
          offsets[i] + static_cast<std::uint32_t>(items[i].tokens.size()),
          items[i].session};
    return HcMixBatch(model_->hc_head(), base.res, false, base.mixed, nullptr,
                      rows, error) &&
           DenseBatch(model_->output(), base.mixed, batch_logits_, rows,
                      error) &&
           HeadLoraRows(std::span(lora_rows.data(), items.size()), 0,
                        base.mixed, batch_logits_, rows, error) &&
           (!detect || DownloadDetectorScores(rows, error));
  };
  bool ok = false;
  try {
    ok = body();
  } catch (...) {
    (void)hipStreamSynchronize(stream_);
    UseScratch(base);
    throw;
  }
  const auto status = hipStreamSynchronize(stream_);
  UseScratch(base);
  if (!ok || !Check(status, error)) {
    return false;
  }
  for (std::size_t i = 0; i < items.size(); ++i) {
    if (diagnostics_active_ && items[i].speculative)
      cycle_diagnostics_.verify_rows += items[i].tokens.size();
    if (items[i].session->Cancelled())
      continue;
    if (detect && Detects(*items[i].session))
      KeepDetectorScores(*items[i].session, offsets[i],
                         static_cast<std::uint32_t>(items[i].tokens.size()),
                         items[i].session->position_, false);
    items[i].session->position_ += items[i].tokens.size();
    if (sparse[i]) {
      items[i].session->blocks_ = complete[i];
    }
    if (items[i].session->kvarn_ && !FinishKvarn(*items[i].session, error))
      return false;
  }
  batch_rows_ = rows;
  wide_rows_ = wide ? rows : 0;
  if (dflash_taps_ != nullptr && rows <= options_.dflash_rows &&
      std::any_of(items.begin(), items.end(), [](const auto& item) {
        return item.session->dflash_taps_;
      })) {
    dflash_tap_first_ = 0;
    dflash_tap_rows_ = rows;
  }
  return true;
}

bool Executor::SelectBatchLogits(std::uint32_t offset, std::uint32_t rows,
                                 float* logits, std::string* error) const {
  if (rows == 0 || rows > std::max(options_.max_logit_rows, wide_rows_) ||
      offset > batch_rows_ || rows > batch_rows_ - offset) {
    return Fail(error, "logit rows outside the completed decode batch");
  }
  const std::size_t vocab = config().vocab_size;
  selected_logits_ = batch_logits_ + static_cast<std::size_t>(offset) * vocab;
  // The pinned staging buffer holds max_logit_rows rows; a wide
  // verification's rows download through it in pieces.
  for (std::uint32_t first = 0; logits != nullptr && first < rows;
       first += options_.max_logit_rows) {
    const std::size_t count =
        std::min(options_.max_logit_rows, rows - first) * vocab;
    if (!Check(hipMemcpyAsync(logits_host_, selected_logits_ + first * vocab,
                              count * sizeof(float), hipMemcpyDeviceToHost,
                              stream_),
               error) ||
        !Check(hipStreamSynchronize(stream_), error)) {
      return false;
    }
    std::copy_n(logits_host_, count, logits + first * vocab);
  }
  return true;
}

}  // namespace gufo::models::qwen4exp::rocm
