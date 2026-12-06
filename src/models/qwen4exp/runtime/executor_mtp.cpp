// MTP: draft rows and logits, the MTP K/V projection, the MTP head, and
// greedy/sampled draft candidates and the MTP forward pass.

#include <array>
#include <span>
#include <vector>

#include "src/models/qwen4exp/mtp_policy.hpp"
#include "src/models/qwen4exp/runtime/attention_plan.hpp"
#include "src/models/qwen4exp/runtime/executor_internal.hpp"

namespace gufo::models::qwen4exp::rocm {
namespace {

/// Draft head prefix rows whose sketch logit lies within this margin of the
/// largest get their exact logit (DraftLogits). Upstream #1459: over 3,500
/// real greedy drafts the exact argmax lay at most 5.9 below the largest
/// sketch logit (mean sketch error 0.66); a row outside it only changes a
/// draft, never verified text. Unlike upstream, rows outside the margin
/// become -infinity, so DraftConfidence sums exact terms only (the dropped
/// tail weighs at most 64 e^-10). NaN inputs leave every prefix row -inf.
constexpr float kDraftSketchMargin = 10.0F;

}  // namespace

bool Executor::AppendDraftRows(Session& session, std::uint32_t first,
                               std::span<const std::int32_t> ids,
                               std::string* error_msg) const {
  if (ids.empty())
    return true;
  if (session.owner_ != this || session.mtp_.draft_rows == nullptr ||
      first > kMtpDraftExtraRows || ids.size() > kMtpDraftExtraRows - first) {
    AssignError(error_msg, "invalid draft table append");
    return false;
  }
  const auto& output = model_->output();
  const std::size_t row_bytes = model_->output_row_bytes();
  for (std::size_t i = 0; i < ids.size(); ++i) {
    if (ids[i] < 0 ||
        static_cast<std::uint32_t>(ids[i]) >= config().GenerationVocabSize()) {
      AssignError(error_msg, "draft table token out of range");
      return false;
    }
    // The ID goes by value, so no host buffer has to outlive the call.
    if ((output.exl3 == nullptr &&
         !Check(
             hipMemcpyAsync(session.mtp_.draft_rows + (first + i) * row_bytes,
                            static_cast<const std::uint8_t*>(output.data) +
                                static_cast<std::size_t>(ids[i]) * row_bytes,
                            row_bytes, hipMemcpyDeviceToDevice, stream_),
             "draft table row", error_msg)) ||
        !Check(hipMemsetD32Async(reinterpret_cast<hipDeviceptr_t>(
                                     session.mtp_.draft_ids + first + i),
                                 ids[i], 1, stream_),
               "draft table id", error_msg))
      return false;
  }
  return true;
}

bool Executor::ClearDraftRows(Session& session, std::uint32_t first,
                              std::string* error_msg) const {
  if (session.owner_ != this || session.mtp_.draft_ids == nullptr ||
      first > kMtpDraftExtraRows) {
    AssignError(error_msg, "invalid draft table clear");
    return false;
  }
  // Stale rows stay; an ID of -1 masks the slot.
  return first == kMtpDraftExtraRows ||
         Check(
             hipMemsetAsync(session.mtp_.draft_ids + first, 0xFF,
                            (kMtpDraftExtraRows - first) * sizeof(std::int32_t),
                            stream_),
             "draft table clear", error_msg);
}

DeviceTensor Executor::DraftTable(const Session& session) const noexcept {
  DeviceTensor table = model_->output();
  table.data = session.mtp_.draft_rows;
  table.rows = kMtpDraftExtraRows;
  return table;
}

bool Executor::DraftLogits(const Session& session, const float* x,
                           float* logits, std::string* error_msg,
                           bool q4k_prefix, bool sketch) const {
  return DraftLogitsBase(session, x, logits, error_msg, q4k_prefix, sketch) &&
         DraftHeadLora(session, x, logits, error_msg);
}

bool Executor::DraftLogitsBase(const Session& session, const float* x,
                               float* logits, std::string* error_msg,
                               bool q4k_prefix, bool sketch) const {
  const auto& prefix = model_->draft_output();
  const bool exl3 = format_.exl3_weights;
  const auto& sk = model_->draft_sketch();
  const bool sketched = sketch && sk.codes != nullptr;
  if (model_->has_draft_copy() && (!exl3 || q4k_prefix || sketched)) {
    // The 4-bit prefix copy, or for a sketched greedy draft its rows near
    // the argmax (the rest -infinity); then the table rows from the head.
    if (sketched) {
      if (qfn_mmq_q4_K_sketch_vec(
              sk.codes, sk.scales, sk.row_scales, prefix.data, x, logits,
              s_.draft_sketch_counters, static_cast<int>(prefix.rows),
              static_cast<int>(prefix.cols), kDraftSketchMargin,
              stream_) != 0) {
        AssignError(error_msg, "Q4_K draft head sketch failed");
        return false;
      }
    } else if (!DraftPrefixQ4K(x, logits, error_msg)) {
      return false;
    }
    if (!exl3) {
      if (!Dense({stream_, exl3_}, DraftTable(session), x, logits + prefix.rows,
                 1, error_msg))
        return false;
      MaskDraftLogits(logits + prefix.rows, session.mtp_.draft_ids,
                      kMtpDraftExtraRows, stream_);
      return true;
    }
    // A zero prefix selects every table row's segment of the EXL3 head.
    Exl3DraftHead(model_->output(), x, logits + prefix.rows, 0,
                  session.mtp_.draft_ids, kMtpDraftExtraRows, exl3_, stream_);
    if (diagnostics_active_ &&
        !DiagnosticCount(exl3_.head_segments, &cycle_diagnostics_.head_segments,
                         error_msg))
      return false;
    return true;
  }
  if (exl3) {
    Exl3DraftHead(model_->output(), x, logits, prefix.rows,
                  session.mtp_.draft_ids, kMtpDraftExtraRows, exl3_, stream_);
    if (diagnostics_active_) {
      cycle_diagnostics_.head_segments += (prefix.rows + 127) / 128;
      if (!DiagnosticCount(exl3_.head_segments,
                           &cycle_diagnostics_.head_segments, error_msg))
        return false;
    }
    return true;
  }
  if (!Dense({stream_, exl3_}, prefix, x, logits, 1, error_msg) ||
      !Dense({stream_, exl3_}, DraftTable(session), x, logits + prefix.rows, 1,
             error_msg))
    return false;
  MaskDraftLogits(logits + prefix.rows, session.mtp_.draft_ids,
                  kMtpDraftExtraRows, stream_);
  return true;
}

bool Executor::DraftPrefixQ4K(const float* x, float* logits,
                              std::string* error_msg,
                              std::uint32_t rows) const {
  // One routed expert per row: each row's logits are the same in any batch
  // (one wave per row and output pair, the row's own Q8_1 input).
  const auto& prefix = model_->draft_output();
  if (s_.draft_head_ids == nullptr || rows == 0 ||
      rows > Scratch::kDraftHeadRows ||
      qfn_mmq_moe_vec(static_cast<int>(core::GgmlType::kQ4_K), prefix.data, x,
                      s_.draft_head_ids, logits, static_cast<int>(prefix.rows),
                      static_cast<int>(prefix.cols), static_cast<int>(rows), 1,
                      1, stream_) != 0) {
    AssignError(error_msg, "Q4_K draft head projection failed");
    return false;
  }
  return true;
}

bool Executor::MtpKvProjection(const DeviceLayer& l, const float* x,
                               std::uint32_t rows,
                               std::string* error_msg) const {
  if (l.attn_qkv.empty()) {
    // When the full EXL3 group would split, retain each individual
    // reduction. Otherwise omitting Q preserves the full group's geometry.
    if (format_.exl3_weights && !prefill_phase &&
        !Exl3FastGroup({&l.attn_q, &l.attn_k, &l.attn_v}))
      return RunMainPlan(
          rows, error_msg,
          [&] {
            return Dense({stream_, exl3_}, l.attn_k, x, s_.k, rows, error_msg);
          },
          [&] {
            return Dense({stream_, exl3_}, l.attn_v, x, s_.v, rows, error_msg);
          });
    const auto basis = format_.exl3_weights ? std::size_t{l.attn_q.rows} +
                                                  l.attn_k.rows + l.attn_v.rows
                                            : 0;
    return RunMainPlan(rows, error_msg, [&] {
      return Exl3Group({&l.attn_k, &l.attn_v}, {s_.k, s_.v}, x, rows, error_msg,
                       basis);
    });
  }
  const LoraNest nest(*this);
  auto kv = l.attn_qkv;
  const TensorRef layout{.type = kv.type, .cols = kv.cols};
  kv.data = static_cast<std::uint8_t*>(kv.data) +
            std::size_t{2} * config().AttentionQDim() * layout.RowBytes();
  kv.rows = 2 * config().AttentionKvDim();
  return RunMainPlan(
      rows, error_msg,
      [&] { return DenseBatch(kv, x, s_.qg, rows, error_msg); },
      [&] {
        return LoraAfter(stream_, nest, l.attn_qkv, x, s_.qg, rows, error_msg,
                         kv.rows, 2 * config().AttentionQDim(), kv.rows);
      });
}

bool Executor::MtpHead(const Session& session, const DeviceMixer& head,
                       const float* res, bool token, bool candidates,
                       const Session* draft, std::string* error_msg,
                       bool sketch) const {
  const std::uint32_t prefix = model_->draft_output().rows;
  const std::uint32_t rows = draft != nullptr ? prefix + kMtpDraftExtraRows
                                              : config().GenerationVocabSize();
  if (diagnostics_active_ && draft == nullptr && format_.exl3_weights)
    cycle_diagnostics_.head_segments += (model_->output().rows + 127) / 128;
  if (!HcMix(head, res, false, s_.mixed, nullptr, 1, error_msg) ||
      !(draft != nullptr
            // The 4-bit prefix copy: every Q8_0-head draft, an EXL3 head's
            // sampled ones; sketched greedy drafts through its sketch.
            ? DraftLogits(*draft, s_.mixed, s_.logits, error_msg, !token,
                          sketch && token)
            : Dense({stream_, exl3_}, model_->output(), s_.mixed, s_.logits, 1,
                    error_msg) &&
                  HeadLora(session, s_.mixed, s_.logits, 1, error_msg))) {
    return false;
  }
  const auto count = std::min<std::uint32_t>(rows, kMtpCandidates);
  if (candidates) {
    MtpTopCandidates(s_.logits, s_.mtp_ids, s_.mtp_scratch_ids, s_.mtp_scores,
                     rows, stream_);
    if (draft != nullptr)
      RemapDraftIds(s_.mtp_ids, count, prefix, draft->mtp_.draft_ids,
                    kMtpDraftExtraRows, stream_);
  }
  if (token) {
    Argmax(s_.logits, s_.mtp_argmax, s_.mtp_token, 1, rows, stream_);
    if (draft != nullptr)
      RemapDraftIds(reinterpret_cast<std::uint32_t*>(s_.mtp_token), 1, prefix,
                    draft->mtp_.draft_ids, kMtpDraftExtraRows, stream_);
    if (!Check(
            hipMemcpyAsync(mtp_token_host_, s_.mtp_token, sizeof(std::int32_t),
                           hipMemcpyDeviceToHost, stream_),
            "draft token download", error_msg)) {
      return false;
    }
  }
  if (candidates) {
    static_assert(offsetof(MtpCandidateLogits, logits) ==
                  kMtpCandidates * sizeof(std::uint32_t));
    const auto bytes =
        offsetof(MtpCandidateLogits, logits) + count * sizeof(float);
    if (!Check(hipMemcpyAsync(mtp_candidates_host_, s_.mtp_ids, bytes,
                              hipMemcpyDeviceToHost, stream_),
               "draft candidates download", error_msg)) {
      return false;
    }
  }
  return true;
}

bool Executor::KeepHiddenRow(Session& session, std::uint32_t row,
                             std::string* error_msg) const {
  if (!session.mtp_enabled_ || session.owner_ != this ||
      row >= std::max(options_.max_speculative, max_copy_rows())) {
    AssignError(error_msg, "invalid kept trunk hidden row");
    return false;
  }
  if (row == 0)
    return true;
  const auto dim = std::size_t{config().HcDim()};
  return Check(
      hipMemcpyAsync(session.mtp_.target_hidden,
                     session.mtp_.target_hidden + row * dim,
                     dim * sizeof(float), hipMemcpyDeviceToDevice, stream_),
      "kept hidden row", error_msg);
}

bool Executor::SetHanRows(const sampling::SamplerState& sampler,
                          GreedyPenaltyRows* rows,
                          std::span<const std::vector<float>* const> row_bias,
                          std::string* error_msg) const {
  const auto& settings = sampler.config();
  if (settings.han_bias() == 0 && !settings.logit_bias_active())
    return true;
  const auto vocab = config().vocab_size;
  try {
    if (settings.han_bias() != 0)
      rows->han_tokens = han_tokens_.Get(settings.han_tokens, vocab, stream_);
    for (std::size_t row = 0; row < row_bias.size() && row < kProposalRows;
         ++row)
      rows->logit_bias[row] =
          logit_bias_.Row(settings.logit_bias, row_bias[row], vocab, stream_);
  } catch (const std::exception& exception) {
    AssignError(error_msg, exception.what());
    return false;
  }
  return true;
}

bool Executor::GreedyMtpPredictions(std::span<ArgmaxCandidate> predictions,
                                    const sampling::SamplerState& sampler,
                                    std::span<const std::int32_t> drafts,
                                    std::string* error_msg) const {
  const auto rows = predictions.size();
  if (rows > kProposalRows && rows < wide_rows_ && drafts.size() == rows &&
      selected_logits_ != nullptr) {
    // A wide copy verification: rows of at most seven at a time, each with
    // the penalty history of the drafts before it.
    const float* logits = selected_logits_;
    auto tentative = sampler.WithoutConstraint();
    bool ok = true;
    for (std::size_t first = 0; ok && first < rows; first += kProposalRows) {
      const auto count = std::min<std::size_t>(kProposalRows, rows - first);
      selected_logits_ = logits + first * config().vocab_size;
      ok = GreedyMtpPredictions(predictions.subspan(first, count), tentative,
                                drafts.subspan(first, count), error_msg);
      for (std::size_t i = first; ok && i < first + count; ++i)
        tentative.Accept(static_cast<sampling::TokenId>(drafts[i]));
    }
    selected_logits_ = logits;
    return ok;
  }
  if (rows == 0 || rows > options_.max_logit_rows || rows > kProposalRows ||
      drafts.size() != rows || s_.mtp_ids == nullptr) {
    AssignError(error_msg, "invalid greedy MTP verification request");
    return false;
  }
  // Proposal selection has finished. Its two ID buffers and argmax scratch
  // can be reused until the next draft head overwrites them.
  const auto vocab = config().vocab_size;
  // Keep the host upload alive until the final stream synchronization. This
  // workspace is shared, never part of a session or its persistent snapshot.
  std::vector<sampling::TokenPenalty> penalties;
  if (sampler.config().penalties_enabled()) {
    penalties.reserve(rows * (sampler.penalties().size() + rows));
    // Drafts may violate the target grammar. Only their conditional penalty
    // history is needed here; FinishDecode checks each winner's grammar.
    auto tentative = sampler.WithoutConstraint();
    GreedyPenaltyRows batch{};
    std::array<const std::vector<float>*, kProposalRows> row_bias{};
    for (std::size_t row = 0; row < rows; ++row) {
      const auto counts = tentative.penalties();
      penalties.insert(penalties.end(), counts.begin(), counts.end());
      batch.offsets[row + 1] = static_cast<std::uint32_t>(penalties.size());
      // Each row's own offsets: a drafted reasoning end starts the answer.
      batch.han_bias[row] = tentative.han_bias();
      row_bias[row] = tentative.logit_bias();
      if (row + 1 < rows)
        tentative.Accept(static_cast<sampling::TokenId>(drafts[row]));
    }
    if (penalties.size() > verification_penalty_capacity_) {
      const auto capacity =
          std::max(penalties.size(), 2 * verification_penalty_capacity_);
      sampling::TokenPenalty* allocated = nullptr;
      if (!Check(hip::AllocateDevice(&allocated, capacity * sizeof(*allocated)),
                 "verification penalty allocation", error_msg))
        return false;
      (void)hipFree(verification_penalties_);
      verification_penalties_ = allocated;
      verification_penalty_capacity_ = capacity;
    }
    batch.penalties = verification_penalties_;
    if (!SetHanRows(sampler, &batch, std::span(row_bias).first(rows),
                    error_msg))
      return false;
    if (!penalties.empty() &&
        !Check(hipMemcpyAsync(verification_penalties_, penalties.data(),
                              penalties.size() * sizeof(penalties.front()),
                              hipMemcpyHostToDevice, stream_),
               "verification penalty upload", error_msg))
      return false;
    const auto& penalties_config = sampler.config();
    PenalizedArgmax(
        VerificationLogits(), batch, penalties_config.repeat_penalty,
        penalties_config.frequency_penalty, penalties_config.presence_penalty,
        reinterpret_cast<PenaltyArgmaxCandidate*>(s_.mtp_scratch_ids),
        s_.mtp_argmax, rows, config().GenerationVocabSize(), stream_, vocab);
  } else {
    gufo::hip::LaunchBatchedGPUArgmax(
        VerificationLogits(), s_.mtp_ids, rows, config().GenerationVocabSize(),
        {reinterpret_cast<float*>(s_.mtp_scratch_ids),
         MtpCandidateWorkspaceSize(vocab)},
        stream_, vocab);
    GatherArgmaxCandidates(VerificationLogits(), s_.mtp_ids, s_.mtp_argmax,
                           static_cast<std::uint32_t>(rows), vocab, stream_);
  }
  const bool copied = Check(
      hipMemcpyAsync(predictions.data(), s_.mtp_argmax,
                     predictions.size_bytes(), hipMemcpyDeviceToHost, stream_),
      "greedy MTP predictions download", error_msg);
  // Drain even after a failed download before releasing the upload source.
  const bool completed = Check(hipStreamSynchronize(stream_),
                               "greedy MTP verification", error_msg);
  return copied && completed;
}

bool Executor::CanCompactWideVerification(const sampling::SamplerState& sampler,
                                          std::size_t rows) {
  return CanCompactMtpVerification(sampler) &&
         sampler.penalties().size() + rows + 8 <= kCompactPenaltyLimit;
}

bool Executor::CanCompactMtpVerification(
    const sampling::SamplerState& sampler) {
  const auto& config = sampler.config();
  return config.uses_random_sampling() && config.top_k > 0 &&
         std::size_t(config.top_k) <= kMtpCandidates &&
         config.min_keep <= kMtpCandidates &&
         sampler.penalties().size() + 8 <= kCompactPenaltyLimit &&
         !sampler.NeedsConstraintMask() &&
         // The candidate tiles rank logit + Han and logit-bias offsets as
         // F32 keys; keep a rank of margin so rounding at the boundary
         // cannot drop the target's last top-k member.
         ((config.han_bias() == 0 && !config.logit_bias_active()) ||
          (std::size_t(config.top_k) < kMtpCandidates &&
           config.min_keep < kMtpCandidates));
}

bool Executor::SampledMtpCandidates(
    std::span<std::span<const sampling::LogitCandidate>> output,
    const sampling::SamplerState& sampler, std::span<const std::int32_t> drafts,
    std::string* error_msg) const {
  const auto rows = output.size();
  if (rows > kProposalRows && rows < wide_rows_ && drafts.size() == rows &&
      selected_logits_ != nullptr &&
      CanCompactWideVerification(sampler, rows)) {
    // A wide copy verification: rows of at most seven at a time, each with
    // the penalty history of the drafts before it, kept beyond the next
    // piece's download.
    const float* logits = selected_logits_;
    auto tentative = sampler.WithoutConstraint();
    wide_candidates_.resize(std::max(wide_candidates_.size(), rows));
    bool ok = true;
    for (std::size_t first = 0; ok && first < rows; first += kProposalRows) {
      const auto count = std::min<std::size_t>(kProposalRows, rows - first);
      std::array<std::span<const sampling::LogitCandidate>, kProposalRows>
          piece{};
      selected_logits_ = logits + first * config().vocab_size;
      ok = SampledMtpCandidates(std::span(piece).first(count), tentative,
                                drafts.subspan(first, count), error_msg);
      for (std::size_t i = 0; ok && i < count; ++i) {
        auto& kept = wide_candidates_[first + i];
        kept.assign(piece[i].begin(), piece[i].end());
        output[first + i] = kept;
        tentative.Accept(static_cast<sampling::TokenId>(drafts[first + i]));
      }
    }
    selected_logits_ = logits;
    return ok;
  }
  if (rows == 0 || rows > kProposalRows || rows >= options_.max_speculative ||
      rows != drafts.size() || verification_ids_ == nullptr ||
      !CanCompactMtpVerification(sampler)) {
    AssignError(error_msg, "invalid compact MTP verification request");
    return false;
  }
  auto& penalties = verification_penalty_host_;
  penalties.clear();
  GreedyPenaltyRows batch{};
  std::array<const std::vector<float>*, kProposalRows> row_bias{};
  auto tentative = sampler.WithoutConstraint();
  for (std::size_t row = 0; row < rows; ++row) {
    const auto counts = tentative.penalties();
    penalties.insert(penalties.end(), counts.begin(), counts.end());
    batch.offsets[row + 1] = penalties.size();
    // Each row's own offsets: a drafted reasoning end starts the answer.
    batch.han_bias[row] = tentative.han_bias();
    row_bias[row] = tentative.logit_bias();
    if (row + 1 < rows)
      tentative.Accept(static_cast<sampling::TokenId>(drafts[row]));
  }
  batch.penalties = verification_penalties_;
  if (!SetHanRows(sampler, &batch, std::span(row_bias).first(rows), error_msg))
    return false;
  if (!penalties.empty() &&
      !Check(hipMemcpyAsync(verification_penalties_, penalties.data(),
                            penalties.size() * sizeof(penalties[0]),
                            hipMemcpyHostToDevice, stream_),
             "compact verification penalties", error_msg))
    return false;
  VerificationCandidates(VerificationLogits(), batch, verification_ids_,
                         verification_scratch_ids_, verification_candidates_,
                         rows, config().GenerationVocabSize(), stream_,
                         config().vocab_size);
  const auto count = rows * kMtpCandidates + penalties.size();
  const bool copied = Check(
      hipMemcpyAsync(verification_candidates_host_, verification_candidates_,
                     count * sizeof(sampling::LogitCandidate),
                     hipMemcpyDeviceToHost, stream_),
      "compact verification candidates", error_msg);
  const bool completed =
      Check(hipStreamSynchronize(stream_), "compact verification", error_msg);
  if (!copied || !completed)
    return false;
  for (std::size_t row = 0; row < rows; ++row)
    output[row] = {
        verification_candidates_host_ + row * kMtpCandidates +
            batch.offsets[row],
        kMtpCandidates + batch.offsets[row + 1] - batch.offsets[row]};
  return true;
}

bool Executor::MtpForward(Session& session,
                          std::span<const std::int32_t> tokens,
                          std::int32_t hidden_row, MtpOutput output,
                          std::string* error_msg,
                          const float* hidden_source) const {
  DiagnosticPhase diagnostic(*this, hidden_row >= 0 ? DiagnosticStage::kCatchUp
                                                    : DiagnosticStage::kDraft);
  DropReadyQ8();
  const auto n = static_cast<std::uint32_t>(tokens.size());
  if (session.owner_ != this ||
      std::any_of(tokens.begin(), tokens.end(), [&](auto t) {
        return t < 0 || static_cast<std::uint32_t>(t) >= config().vocab_size;
      })) {
    AssignError(error_msg, "invalid MTP session or token");
    return false;
  }
  if (!session.CheckCancellation(error_msg))
    return false;
  if (!session.mtp_enabled_) {
    AssignError(error_msg, "no MTP block loaded");
    return false;
  }

  if (n == 0 || n > scratch_rows_ || (hidden_row < 0 && n != 1) ||
      (hidden_row >= 0 &&
       static_cast<std::uint32_t>(hidden_row) + n >
           (hidden_source
                ? scratch_rows_
                : std::max(options_.max_speculative, max_copy_rows())))) {
    AssignError(error_msg, "MTP batch outside the kept hidden rows");
    return false;
  }
  if (output.trace != nullptr &&
      !output.trace->Valid(config().hidden_size, config().HcDim())) {
    AssignError(error_msg, "invalid MTP trace destinations");
    return false;
  }
  if ((hidden_row < 0 && !session.mtp_.residual_valid) ||
      (output.kv_only &&
       (hidden_row < 0 || output.token != nullptr ||
        output.candidates != nullptr || output.trace != nullptr))) {
    AssignError(error_msg, "MTP residual requires a full known-hidden forward");
    return false;
  }
  const std::uint32_t pos = session.mtp_.position;
  if (pos + n > session.max_context_) {
    AssignError(error_msg, "MTP context is full");
    return false;
  }
  session.EnsureKvRows(pos + n);
  if (session.continuation_hooks_)
    session.continuation_hooks_->BeforeWrite(
        true, pos, pos + n, session.mtp_.blocks,
        PooledBlocksAt(config(), pos + n, session.mtp_.blocks).after);
  session.PreserveSnapshots(session.position_, session.mtp_.position);
  ++session.mutation_epoch_;
  session.mtp_.residual_valid = false;
  std::copy(tokens.begin(), tokens.end(), tokens_host_);
  control_host_->position = session.position_;
  control_host_->blocks = session.blocks_;
  control_host_->mtp_position = pos;
  control_host_->hidden_row = hidden_row;
  control_host_->mtp_blocks = session.mtp_.blocks;
  const auto& c = config();
  const auto pooled = PooledBlocksAt(c, pos + n, session.mtp_.blocks);
  const bool sparse = pooled.sparse;
  const auto complete = pooled.complete;
  const auto pool = pooled.pool;
  const auto graph_pool = n / c.compress_ratio + 1;
  const bool graph = !diagnostics_active_ && output.trace == nullptr &&
                     hidden_source == nullptr && n <= kVecBatch &&
                     pool <= graph_pool &&
                     pos + 1 >= session.VisionLayout().PrefixLength();
  // Captured graphs bake in the head; key on the one this draft reads.
  const bool subset = UseDraftSubset(session, output.draft_subset) &&
                      (output.token != nullptr || output.candidates != nullptr);
  const bool sketch = subset && output.sketch && output.token != nullptr &&
                      model_->draft_sketch().codes != nullptr;
  const std::uint64_t key =
      static_cast<std::uint64_t>(n) |
      (static_cast<std::uint64_t>(hidden_row < 0) << 32) |
      (std::uint64_t{1} << 40) |
      (std::uint64_t{output.token != nullptr} << 41) |
      (std::uint64_t{output.candidates != nullptr} << 43) |
      (std::uint64_t{sparse} << 44) | (std::uint64_t{output.kv_only} << 45) |
      (std::uint64_t{subset} << 46) | (std::uint64_t{sketch} << 47);
  const auto body = [&] {
    return MtpBody(session, n, pos, output.token != nullptr,
                   output.candidates != nullptr, error_msg,
                   graph ? graph_pool : pool, hidden_source, output.trace,
                   output.kv_only, subset, sketch);
  };
  if (!Run(session, key, graph, body, error_msg)) {
    return false;
  }
  if (output.token != nullptr) {
    *output.token = *mtp_token_host_;
  }
  if (output.candidates != nullptr) {
    *output.candidates = *mtp_candidates_host_;
  }
  session.mtp_.position = pos + n;
  if (diagnostics_active_ && hidden_row >= 0)
    cycle_diagnostics_.catch_up_rows += n;
  session.mtp_.residual_valid = !output.kv_only;
  if (sparse)
    session.mtp_.blocks = complete;
  return true;
}

bool Executor::StoreMtpCacheRows(const DeviceLayer& l, Session& session,
                                 std::uint32_t n, std::uint32_t pos,
                                 std::uint32_t pool, bool project_index,
                                 std::string* error) const {
  const Config& c = config();
  auto separate = [&] {
    PrepareAttentionKv(
        s_.k, s_.v, l.attn_k_norm.f32(), session.mtp_.k_cache,
        session.mtp_.v_cache, n, c.num_kv_heads, c.head_dim, c.rotary_dim,
        &session.control_->mtp_position, c.rope_theta, c.rms_eps, stream_,
        session.vision_input_.rope(), yarn_, session.mtp_.kv_blocks);
    return true;
  };
  auto packed = [&] {
    if (PrepareAttention(
            s_.qg, 2 * c.AttentionKvDim(), nullptr, l.attn_k_norm.f32(),
            nullptr, nullptr, session.mtp_.k_cache, session.mtp_.v_cache, n, 0,
            c.num_kv_heads, c.head_dim, c.rotary_dim,
            &session.control_->mtp_position, c.rope_theta, c.rms_eps, stream_,
            session.vision_input_.rope(), false, yarn_, session.mtp_.kv_blocks))
      return true;
    AssignError(error, "MTP cache projection failed");
    return false;
  };
  auto project = [&] {
    return DenseBatch(l.indexer_k, s_.mixed, s_.ik, n, error);
  };
  auto store = [&] {
    StoreRows(s_.ik, session.mtp_.index_k, n, c.indexer_head_dim,
              &session.control_->mtp_position, session.index_capacity_,
              stream_);
    return true;
  };
  auto compress = [&] {
    PoolIndexerBlocks(
        session.mtp_.index_k, l.indexer_k_norm.f32(), session.mtp_.block_k,
        &session.control_->mtp_blocks, &session.control_->mtp_position, n, pool,
        c.compress_ratio, c.indexer_head_dim, c.rotary_dim, c.rope_theta,
        c.rms_eps, session.index_capacity_, stream_,
        session.vision_input_.rope(), yarn_, session.mtp_.kv_blocks);
    return true;
  };
  using core::plan::Step;
  const auto bind = [&](auto& op) { return Step::Bind(op, {n}); };
  const auto kv = l.attn_qkv.empty() ? bind(separate) : bind(packed);
  std::array<Step, 4> steps;
  std::size_t count = 0;
  route::ScheduleMtpCache(project_index, pos + n > c.indexer_top_k, kv,
                          bind(project), bind(store), bind(compress),
                          [&](Step op) { steps[count++] = op; });
  return RunLayerPlan(std::span(steps).first(count), error);
}

bool Executor::MtpBody(Session& session, std::uint32_t n, std::uint32_t pos,
                       bool token, bool candidates, std::string* error_msg,
                       std::uint32_t pool_grid, const float* hidden_source,
                       MtpTrace* trace, bool kv_only, bool draft_subset,
                       bool sketch) const {
  const Config& c = config();
  // s_.mtp_res aliases s_.res and s_.mtp_embd aliases s_.mixed: a staging
  // entry or deferred update an earlier pass left names this pass's inputs.
  ResetPassState();
  const LoraPassScope lora_scope(*this, session);
  const DeviceLayer& l = model_->mtp();
  const std::uint32_t hc_dim = c.HcDim();
  const std::size_t final_row = static_cast<std::size_t>(n - 1) * hc_dim;
  const auto copy_trace = [&](const float* source,
                              std::span<float> destination) {
    return destination.empty() ||
           Check(hipMemcpyAsync(destination.data(), source,
                                destination.size_bytes(), hipMemcpyDeviceToHost,
                                stream_),
                 "MTP trace download", error_msg);
  };
  if (!Check(hipMemcpyAsync(session.control_, control_host_,
                            sizeof(Session::Control), hipMemcpyHostToDevice,
                            stream_),
             "control upload", error_msg) ||
      !Check(hipMemcpyAsync(s_.tokens, tokens_host_, n * sizeof(std::int32_t),
                            hipMemcpyHostToDevice, stream_),
             "token upload", error_msg)) {
    return false;
  }
  EmbedTokens(model_->token_embd().data, SmallType(model_->token_embd().type),
              s_.tokens, s_.mtp_embd, n, c.hidden_size, 1, stream_);
  // MTP embeds shifted token IDs. Visual information arrives in the trunk
  // hidden stream; image embeddings belong only to the target input.
  RmsNormRows(s_.mtp_embd, l.nextn_enorm.f32(), s_.mtp_embd, n, c.hidden_size,
              1, c.rms_eps, stream_);
  // The hidden input: kept trunk rows from `hidden_row`, or the block's
  // own carried residual.
  const float* hidden = s_.mtp_h;
  if (hidden_source && control_host_->hidden_row >= 0) {
    // Eager catch-up can normalize the trunk rows directly. Graphs use the
    // device-selected source below because their hidden-row index can change
    // on replay. Neither path modifies the trunk residual.
    hidden = hidden_source +
             static_cast<std::size_t>(control_host_->hidden_row) * hc_dim;
  } else {
    MtpHidden(hidden_source ? hidden_source : session.mtp_.target_hidden,
              session.mtp_.h, &session.control_->hidden_row, s_.mtp_h, n,
              hc_dim, stream_);
  }
  // Unlike the HC mixers, this normalization spans the complete HC * H row.
  RmsNormRows(hidden, l.nextn_hnorm.f32(), s_.mtp_h, n, hc_dim, 1, c.rms_eps,
              stream_);
  if (trace && !copy_trace(s_.mtp_h + final_row, trace->normalized_hidden))
    return false;
  // These projections determine persistent draft KV. Use the same row-wise
  // activation quantization and reduction for prompt chunks and decode;
  // changing between F16 GEMM and Q8 GEMV changes sampled replay after reuse.
  if (!DenseBatch(l.nextn_fc_embedding, s_.mtp_embd, s_.mtp_eproj, n,
                  error_msg) ||
      !DenseBatch(l.nextn_fc_hidden, s_.mtp_h, s_.mtp_res, n * c.hc_count,
                  error_msg)) {
    return false;
  }
  MtpAddEmbedding(s_.mtp_eproj, s_.mtp_res, n, c.hidden_size, c.hc_count,
                  stream_);
  if (trace && !copy_trace(s_.mtp_res + final_row, trace->fused))
    return false;
  Session::AttentionState attn;
  attn.rope = session.vision_input_.rope();
  attn.k_cache = session.mtp_.k_cache;
  attn.v_cache = session.mtp_.v_cache;
  attn.index_k = session.mtp_.index_k;
  attn.index_capacity = session.index_capacity_;
  attn.block_k = session.mtp_.block_k;
  attn.kv_blocks = session.mtp_.kv_blocks;
  // The draft block's attention runs at its own position.
  // Catch-up exports KV for every row but only carries its final residual.
  // Preserve that row's original query tile; earlier attention results
  // never contribute to the carried state.
  const bool last_only =
      !token && !candidates && n > 32 && control_host_->hidden_row >= 0;
  // Keep the final 128-column tile (and its predecessor for short tails).
  // At least 96 rows retain the wide mixer/projection arithmetic. Attention
  // still writes every KV/indexer row before the scratch view is narrowed.
  // Short catch-up also carries only its final row. Keep two rows so the
  // router and projections retain their multi-row arithmetic; the single
  // row route has a different floating-point reduction.
  const auto skipped =
      control_host_->hidden_row >= 0 && n > 2 && n <= kVecBatch
          ? n - 2
          : (last_only && n >= 224 ? (n - 96) / 128 * 128 : 0U);
  const bool cache_only =
      kv_only && (!l.attn_qkv.empty() ||
                  (l.attn_k.exl3 != nullptr && l.attn_v.exl3 != nullptr));
  if (!HcMixBatch(l.hc_attn, s_.mtp_res, false, s_.mixed,
                  cache_only ? nullptr : s_.inject, n, error_msg)) {
    return false;
  }
  if (cache_only) {
    if (diagnostics_active_)
      cycle_diagnostics_.cache_only_rows += n;
    // Known trunk rows replace the predictor residual on the next forward.
    // Only K/V and pooled indexer keys survive this catch-up.
    return MtpKvProjection(l, s_.mixed, n, error_msg) &&
           StoreMtpCacheRows(l, session, n, pos, pool_grid, true, error_msg);
  }
  if (!ProjectBatchInputs(l, n, error_msg))
    return false;
  if (!Attention(l, attn, s_.mixed, s_.block_out, n,
                 &session.control_->mtp_position, &session.control_->mtp_blocks,
                 pos, pool_grid, session.max_context_,
                 pos + n > c.indexer_top_k, error_msg, last_only, true,
                 skipped == 0)) {
    return false;
  }
  struct RestoreScratch {
    const Executor* executor;
    Scratch scratch;
    bool changed;
    ~RestoreScratch() {
      if (changed)
        executor->UseScratch(scratch);
    }
  } restore{this, s_, skipped != 0};
  const auto tail_rows = n - skipped;
  const auto tail_last = static_cast<std::size_t>(tail_rows - 1) * hc_dim;
  if (skipped != 0) {
    auto tail = RowScratch(s_, skipped);
    // Keep the producer's inject stride: it may use vectorized partials or
    // a single quantized projection rather than RowScratch's scalar layout.
    tail.inject = s_.inject + static_cast<std::size_t>(skipped) * c.hc_count *
                                  handoff_.inject_parts;
    UseScratch(tail);
    if (!RunMainPlan(tail_rows, error_msg, [&] {
          return Dense({stream_, exl3_}, l.attn_out, s_.ctx, s_.block_out,
                       tail_rows, error_msg);
        }))
      return false;
  }
  // A trace reads the residual before the mixer: only then is the combine
  // not left to the fused decode mixer.
  Combine(s_.mtp_res, l.hc_ffn.norm.f32(), tail_rows, nullptr, false, {},
          trace == nullptr ? &l.hc_ffn : nullptr);
  if (trace && !copy_trace(s_.mtp_res + tail_last, trace->attention))
    return false;
  if (!session.CheckCancellation(error_msg))
    return false;
  const DeviceTensor* const shared_rotate[] = {&l.shexp_gate, &l.shexp_up};
  const std::uint16_t* shared_rotated = nullptr;
  const bool mixed_ok =
      HcMix(l.hc_ffn, s_.mtp_res, true, s_.mixed, s_.inject, tail_rows,
            error_msg, false, false, shared_rotate, &l.router, &shared_rotated);
  if (!mixed_ok ||
      (trace && !copy_trace(s_.mixed + static_cast<std::size_t>(tail_rows - 1) *
                                           c.hidden_size,
                            trace->ffn_input))) {
    return false;
  }
  if (skipped != 0 && tail_rows == 2)
    // Row 0 is rewritten below; its slab row is stale.
    shared_rotated = nullptr;
  if (skipped != 0 && tail_rows == 2 &&
      !Check(hipMemcpyAsync(s_.mixed, s_.mixed + c.hidden_size,
                            c.hidden_size * sizeof(float),
                            hipMemcpyDeviceToDevice, stream_),
             "MTP tail padding", error_msg)) {
    return false;
  }
  // The discarded padding row shares the final row's routed experts, so
  // preserving multi-row arithmetic does not reread another expert set.
  if (!Moe(l, s_.mixed, s_.block_out, tail_rows, error_msg, last_only, false,
           shared_rotated)) {
    return false;
  }
  Combine(s_.mtp_res, nullptr, tail_rows);
  if (trace &&
      !copy_trace(s_.block_out +
                      static_cast<std::size_t>(tail_rows - 1) * c.hidden_size,
                  trace->ffn_output))
    return false;
  if (trace && !copy_trace(s_.mtp_res + tail_last, trace->hidden))
    return false;
  if (trace && !trace->head.empty()) {
    if (!HcMix(l.nextn_head, s_.mtp_res + tail_last, false, s_.mixed, nullptr,
               1, error_msg) ||
        !copy_trace(s_.mixed, trace->head))
      return false;
  }
  const float* last = s_.mtp_res + tail_last;
  if (!Check(hipMemcpyAsync(session.mtp_.h, last, hc_dim * sizeof(float),
                            hipMemcpyDeviceToDevice, stream_),
             "MTP hidden carry", error_msg)) {
    return false;
  }
  return (!token && !candidates) ||
         MtpHead(session, l.nextn_head, last, token, candidates,
                 draft_subset ? &session : nullptr, error_msg, sketch);
}

}  // namespace gufo::models::qwen4exp::rocm
