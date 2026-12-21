// MTP: draft rows and logits, the MTP K/V projection, the MTP head, and
// greedy/sampled draft candidates and the MTP forward pass.

#include <array>
#include <span>
#include <vector>

#include "src/models/qwen4exp/mtp_plan.hpp"
#include "src/models/qwen4exp/mtp_policy.hpp"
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
    if ((row_bytes &&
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
                           bool q4k_prefix, bool sketch, ConvertedRows input) {
  return (this->*draft_head_launch_)(session, x, logits, error_msg, q4k_prefix,
                                     sketch, input) &&
         DraftHeadLora(session, x, logits, error_msg);
}

void Executor::BindDraftHead() {
  draft_head_launch_ = format_.descriptor_workspace
                           ? &Executor::DraftLogitsBase<true>
                           : &Executor::DraftLogitsBase<false>;
}

template<bool Compressed>
bool Executor::DraftLogitsBase(const Session& session, const float* x,
                               float* logits, std::string* error_msg,
                               bool q4k_prefix, bool sketch,
                               ConvertedRows input) {
  const auto& prefix = model_->draft_output();
  const auto& sk = model_->draft_sketch();
  const bool sketched = sketch && sk.codes != nullptr;
  const bool copied =
      model_->has_draft_copy() && (!Compressed || q4k_prefix || sketched);
  if (copied) {
    // The 4-bit prefix copy, or for a sketched greedy draft its rows near
    // the argmax (the rest -infinity); then the table rows from the head.
    if (sketched) {
      if (::gufo::hip::ggml::SketchRows(
              static_cast<const DraftSketchGroup*>(sk.codes), sk.scales,
              sk.row_scales, prefix.data, x, logits, s_.draft_sketch_maximum,
              static_cast<int>(prefix.rows), static_cast<int>(prefix.cols),
              kDraftSketchMargin, stream_) != 0) {
        AssignError(error_msg, "compact draft head sketch failed");
        return false;
      }
    } else if (!ProjectDraftCopy(x, logits, error_msg)) {
      return false;
    }
  }
  if constexpr (Compressed) {
    const unsigned exact_prefix = copied ? 0 : prefix.rows;
    Exl3DraftHead(model_->output(), x, logits + (copied ? prefix.rows : 0),
                  exact_prefix, session.mtp_.draft_ids, kMtpDraftExtraRows,
                  exl3_, stream_);
    if (diagnostics_active_) {
      cycle_diagnostics_.head_segments += (exact_prefix + 127) / 128;
      if (!DiagnosticCount(exl3_.head_segments,
                           &cycle_diagnostics_.head_segments, error_msg))
        return false;
    }
    return true;
  }
  if ((!copied && !Dense({stream_, exl3_, nullptr, input}, prefix, x, logits, 1,
                         error_msg)) ||
      !Dense({.stream = stream_,
              .scratch = exl3_,
              .input = input,
              .basis = &draft_table_basis_},
             DraftTable(session), x, logits + prefix.rows, 1, error_msg))
    return false;
  MaskDraftLogits(logits + prefix.rows, session.mtp_.draft_ids,
                  kMtpDraftExtraRows, stream_);
  return true;
}

bool Executor::ProjectDraftCopy(const float* x, float* logits,
                                std::string* error_msg,
                                std::uint32_t rows) const {
  const auto& copy = model_->draft_output();
  if (!gufo::hip::ggml::ProjectRows(copy.type, copy.data, x, logits, rows,
                                    copy.rows, copy.cols, copy.cols, copy.rows,
                                    stream_)) {
    AssignError(error_msg, "packed draft head projection failed");
    return false;
  }
  return true;
}

bool Executor::MtpHead(const Session& session, const DeviceMixer& head,
                       const float* res, bool token, bool candidates,
                       const Session* draft, std::string* error_msg,
                       bool sketch) {
  const std::uint32_t prefix = model_->draft_output().rows;
  const std::uint32_t rows = draft != nullptr ? prefix + kMtpDraftExtraRows
                                              : config().GenerationVocabSize();
  const bool packed = model_->has_full_draft_copy();
  if (diagnostics_active_ && draft == nullptr && !packed &&
      format_.descriptor_workspace)
    cycle_diagnostics_.head_segments += (model_->output().rows + 127) / 128;
  HcMixed mixed;
  if (!HcMix(head, res, s_.mixed, nullptr, 1, error_msg, false, false, {},
             nullptr, {}, &mixed) ||
      !(draft != nullptr
            // The 4-bit prefix copy: every Q8_0-head draft, an EXL3 head's
            // sampled ones; sketched greedy drafts through its sketch.
            ? DraftLogits(*draft, s_.mixed, s_.logits, error_msg, !token,
                          sketch && token, mixed)
            : (packed
                   ? ProjectDraftCopy(s_.mixed, s_.logits, error_msg)
                   : Dense({stream_, exl3_, nullptr, mixed}, model_->output(),
                           s_.mixed, s_.logits, 1, error_msg)) &&
                  HeadLora(session, s_.mixed, s_.logits, 1, error_msg))) {
    return false;
  }
  const auto count = std::min<std::uint32_t>(rows, kMtpCandidates);
  if (candidates) {
    MtpTopCandidates(s_.logits, s_.mtp_ids, s_.mtp_scratch_ids, rows, stream_);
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
                          std::string* error_msg) {
  const auto& settings = sampler.config();
  if (settings.han_bias() == 0 && !settings.logit_bias_active())
    return true;
  const auto vocab = config().vocab_size;
  // A new token set or bias upload waits for the stream inside Get.
  const auto waits = [&] {
    return han_tokens_.Synchronizations() + logit_bias_.Synchronizations();
  };
  const auto before = waits();
  try {
    if (settings.han_bias() != 0)
      rows->han_tokens = han_tokens_.Get(settings.han_tokens, vocab, stream_);
    for (std::size_t row = 0; row < row_bias.size() && row < kTileDrafts; ++row)
      rows->logit_bias[row] =
          logit_bias_.Row(settings.logit_bias, row_bias[row], vocab, stream_);
  } catch (const std::exception& exception) {
    CountSyncs(waits() - before);
    AssignError(error_msg, exception.what());
    return false;
  }
  CountSyncs(waits() - before);
  return true;
}

Executor::Readback::~Readback() {
  // A failed call may leave copies and kernels reading uploads held here.
  if (queued_)
    (void)hipStreamSynchronize(e_.stream_);
}

bool Executor::Readback::Reserve(std::size_t argmax, std::size_t candidates,
                                 std::size_t penalties, std::uint32_t staged,
                                 std::string* error) {
  if (argmax_rows_ + argmax > kVerificationArgmaxRows ||
      candidates_ + candidates > e_.verification_candidate_capacity_ ||
      penalties_ + penalties > e_.verification_penalty_capacity_ ||
      staged_ + staged > e_.options_.max_logit_rows)
    return Flush(error);
  return true;
}

bool Executor::Readback::Flush(std::string* error) {
  if (!queued_)
    return true;
  bool copied =
      (argmax_rows_ == 0 ||
       Check(hipMemcpyAsync(e_.verification_argmax_host_, argmax_,
                            argmax_rows_ * sizeof(ArgmaxCandidate),
                            hipMemcpyDeviceToHost, e_.stream_),
             "greedy MTP predictions download", error)) &&
      (candidates_ == 0 ||
       Check(hipMemcpyAsync(e_.verification_candidates_host_,
                            e_.verification_candidates_,
                            candidates_ * sizeof(sampling::LogitCandidate),
                            hipMemcpyDeviceToHost, e_.stream_),
             "compact verification candidates", error));
  // Drain even after a failed download before releasing the upload sources.
  e_.CountSync();
  const bool completed =
      Check(hipStreamSynchronize(e_.stream_), "MTP verification", error);
  queued_ = false;
  if (copied && completed) {
    for (const auto& copy : copies_)
      std::memcpy(copy.destination, copy.source, copy.bytes);
    for (const auto& kept : kept_) {
      const auto* first = e_.verification_candidates_host_ + kept.first;
      auto& rows = e_.verified_candidates_[kept.row];
      rows.assign(first, first + kept.count);
      *kept.output = rows;
    }
  }
  copies_.clear();
  kept_.clear();
  uploads_.clear();
  staged_ = 0;
  argmax_rows_ = candidates_ = penalties_ = 0;
  return copied && completed;
}

bool Executor::Readback::Rows(const float* device, std::uint32_t rows,
                              float* host, std::string* error) {
  const std::size_t vocab = e_.config().vocab_size;
  const auto limit = e_.options_.max_logit_rows;
  for (std::uint32_t first = 0; first < rows; first += limit) {
    const auto count = std::min(limit, rows - first);
    if (!Reserve(0, 0, 0, count, error))
      return false;
    auto* staged = e_.logits_host_ + std::size_t{staged_} * vocab;
    const std::size_t bytes = std::size_t{count} * vocab * sizeof(float);
    if (!Check(hipMemcpyAsync(staged, device + std::size_t{first} * vocab,
                              bytes, hipMemcpyDeviceToHost, e_.stream_),
               "verification rows download", error))
      return false;
    queued_ = true;
    copies_.push_back({staged, host + std::size_t{first} * vocab, bytes});
    staged_ += count;
  }
  return true;
}

bool Executor::Readback::Argmax(const float* logits, std::uint32_t rows,
                                ArgmaxCandidate* out, std::string* error) {
  const auto vocab = e_.config().vocab_size;
  if (rows == 0 || e_.s_.mtp_ids == nullptr) {
    AssignError(error, "invalid greedy MTP verification request");
    return false;
  }
  // The predictions buffer holds kVerificationArgmaxRows rows; wider spans
  // take one launch per filled buffer.
  for (std::uint32_t first = 0; first < rows;
       first += kVerificationArgmaxRows) {
    const auto count = std::min(
        static_cast<std::uint32_t>(kVerificationArgmaxRows), rows - first);
    const float* tile = logits + std::size_t{first} * vocab;
    if (!Reserve(count, 0, 0, 0, error))
      return false;
    queued_ = true;
    gufo::hip::LaunchBatchedGPUArgmax(
        tile, e_.s_.mtp_ids, count, e_.config().GenerationVocabSize(),
        {reinterpret_cast<float*>(e_.s_.mtp_scratch_ids),
         MtpCandidateWorkspaceSize(vocab)},
        e_.stream_, vocab);
    GatherArgmaxCandidates(tile, e_.s_.mtp_ids, argmax_ + argmax_rows_, count,
                           vocab, e_.stream_);
    copies_.push_back({e_.verification_argmax_host_ + argmax_rows_, out + first,
                       std::size_t{count} * sizeof(ArgmaxCandidate)});
    argmax_rows_ += count;
  }
  return true;
}

bool Executor::Readback::GreedyRows(const float* logits,
                                    const sampling::SamplerState& sampler,
                                    std::span<const std::int32_t> drafts,
                                    ArgmaxCandidate* out, std::string* error) {
  const auto rows = drafts.size();
  if (!sampler.config().penalties_enabled())
    return Argmax(logits, static_cast<std::uint32_t>(rows), out, error);
  if (rows <= kTileDrafts)
    return Greedy(logits, sampler, drafts, out, error);
  // Penalties verify one tile at a time, each with the penalty history of
  // the drafts before it.
  auto tentative = sampler.WithoutConstraint();
  const std::size_t vocab = e_.config().vocab_size;
  for (std::size_t first = 0; first < rows; first += kTileDrafts) {
    const auto count = std::min<std::size_t>(kTileDrafts, rows - first);
    if (!Greedy(logits + first * vocab, tentative, drafts.subspan(first, count),
                out + first, error))
      return false;
    for (std::size_t i = first; i < first + count; ++i)
      tentative.Accept(static_cast<sampling::TokenId>(drafts[i]));
  }
  return true;
}

bool Executor::Readback::SampledRows(
    const float* logits, const sampling::SamplerState& sampler,
    std::span<const std::int32_t> drafts,
    std::span<std::span<const sampling::LogitCandidate>> output,
    std::size_t kept, std::string* error) {
  const auto rows = output.size();
  if (rows <= kTileDrafts)
    return Sampled(logits, sampler, drafts, output, kept, error);
  if (drafts.size() != rows || !CanCompactWideVerification(sampler, rows)) {
    AssignError(error, "invalid compact MTP verification request");
    return false;
  }
  // One penalty tile at a time, each with the history of the drafts before.
  auto tentative = sampler.WithoutConstraint();
  const std::size_t vocab = e_.config().vocab_size;
  for (std::size_t first = 0; first < rows; first += kTileDrafts) {
    const auto count = std::min<std::size_t>(kTileDrafts, rows - first);
    if (!Sampled(logits + first * vocab, tentative,
                 drafts.subspan(first, count), output.subspan(first, count),
                 kept + first, error))
      return false;
    for (std::size_t i = first; i < first + count; ++i)
      tentative.Accept(static_cast<sampling::TokenId>(drafts[i]));
  }
  return true;
}

std::vector<sampling::TokenPenalty> Executor::Readback::PenaltyRows(
    const sampling::SamplerState& sampler, std::span<const std::int32_t> drafts,
    GreedyPenaltyRows* batch, std::span<const std::vector<float>*> row_bias) {
  const auto rows = drafts.size();
  std::vector<sampling::TokenPenalty> penalties;
  penalties.reserve(rows * (sampler.penalties().size() + rows));
  // Drafts may violate the target grammar. Only their conditional penalty
  // history is needed here; FinishDecode checks each winner's grammar.
  auto tentative = sampler.WithoutConstraint();
  for (std::size_t row = 0; row < rows; ++row) {
    const auto counts = tentative.penalties();
    penalties.insert(penalties.end(), counts.begin(), counts.end());
    batch->offsets[row + 1] = static_cast<std::uint32_t>(penalties.size());
    // Each row's own offsets: a drafted reasoning end starts the answer.
    batch->han_bias[row] = tentative.han_bias();
    row_bias[row] = tentative.logit_bias();
    if (row + 1 < rows)
      tentative.Accept(static_cast<sampling::TokenId>(drafts[row]));
  }
  return penalties;
}

bool Executor::Readback::Upload(std::vector<sampling::TokenPenalty> penalties,
                                GreedyPenaltyRows* batch, std::string* error) {
  if (!Reserve(0, 0, penalties.size(), 0, error))
    return false;
  // Only greedy verification grows the shared storage; nothing queued reads
  // it after the flush above.
  if (penalties.size() > e_.verification_penalty_capacity_) {
    const auto capacity =
        std::max(penalties.size(), 2 * e_.verification_penalty_capacity_);
    sampling::TokenPenalty* allocated = nullptr;
    if (!Check(hip::AllocateDevice(&allocated, capacity * sizeof(*allocated)),
               "verification penalty allocation", error))
      return false;
    (void)hipFree(e_.verification_penalties_);
    e_.verification_penalties_ = allocated;
    e_.verification_penalty_capacity_ = capacity;
  }
  batch->penalties = e_.verification_penalties_ + penalties_;
  if (penalties.empty())
    return true;
  queued_ = true;
  const auto bytes = penalties.size() * sizeof(penalties.front());
  const bool uploaded = Check(
      hipMemcpyAsync(e_.verification_penalties_ + penalties_, penalties.data(),
                     bytes, hipMemcpyHostToDevice, e_.stream_),
      "verification penalty upload", error);
  penalties_ += penalties.size();
  uploads_.push_back(std::move(penalties));
  return uploaded;
}

bool Executor::Readback::Greedy(const float* logits,
                                const sampling::SamplerState& sampler,
                                std::span<const std::int32_t> drafts,
                                ArgmaxCandidate* out, std::string* error) {
  const auto rows = static_cast<std::uint32_t>(drafts.size());
  if (rows == 0 || rows > e_.options_.max_logit_rows || rows > kTileDrafts ||
      e_.s_.mtp_ids == nullptr) {
    AssignError(error, "invalid greedy MTP verification request");
    return false;
  }
  if (!sampler.config().penalties_enabled())
    return Argmax(logits, rows, out, error);
  GreedyPenaltyRows batch{};
  std::array<const std::vector<float>*, kTileDrafts> row_bias{};
  auto penalties =
      PenaltyRows(sampler, drafts, &batch, std::span(row_bias).first(rows));
  // Make room for the predictions first: a flush after the upload would
  // release it before the kernel below reads it.
  if (!Reserve(rows, 0, penalties.size(), 0, error) ||
      !Upload(std::move(penalties), &batch, error) ||
      !e_.SetHanRows(sampler, &batch, std::span(row_bias).first(rows), error))
    return false;
  queued_ = true;
  const auto& config = sampler.config();
  PenalizedArgmax(
      logits, batch, config.repeat_penalty, config.frequency_penalty,
      config.presence_penalty,
      reinterpret_cast<PenaltyArgmaxCandidate*>(e_.s_.mtp_scratch_ids),
      argmax_ + argmax_rows_, rows, e_.config().GenerationVocabSize(),
      e_.stream_, e_.config().vocab_size);
  copies_.push_back({e_.verification_argmax_host_ + argmax_rows_, out,
                     std::size_t{rows} * sizeof(ArgmaxCandidate)});
  argmax_rows_ += rows;
  return true;
}

bool Executor::Readback::Sampled(
    const float* logits, const sampling::SamplerState& sampler,
    std::span<const std::int32_t> drafts,
    std::span<std::span<const sampling::LogitCandidate>> output,
    std::size_t kept, std::string* error) {
  const auto rows = output.size();
  if (rows == 0 || rows > kTileDrafts || rows >= e_.options_.max_speculative ||
      rows != drafts.size() || e_.verification_candidates_ == nullptr ||
      !CanCompactMtpVerification(sampler)) {
    AssignError(error, "invalid compact MTP verification request");
    return false;
  }
  GreedyPenaltyRows batch{};
  std::array<const std::vector<float>*, kTileDrafts> row_bias{};
  auto penalties =
      PenaltyRows(sampler, drafts, &batch, std::span(row_bias).first(rows));
  const auto count = rows * kMtpCandidates + penalties.size();
  if (count > e_.verification_candidate_capacity_ ||
      penalties.size() > e_.verification_penalty_capacity_) {
    AssignError(error, "invalid compact MTP verification request");
    return false;
  }
  if (!Reserve(0, count, penalties.size(), 0, error) ||
      !Upload(std::move(penalties), &batch, error) ||
      !e_.SetHanRows(sampler, &batch, std::span(row_bias).first(rows), error))
    return false;
  queued_ = true;
  VerificationCandidates(logits, batch, e_.s_.mtp_ids, e_.s_.mtp_scratch_ids,
                         e_.verification_candidates_ + candidates_,
                         static_cast<std::uint32_t>(rows),
                         e_.config().GenerationVocabSize(), e_.stream_,
                         e_.config().vocab_size);
  if (e_.verified_candidates_.size() < kept + rows)
    e_.verified_candidates_.resize(kept + rows);
  for (std::size_t row = 0; row < rows; ++row)
    kept_.push_back(
        {candidates_ + row * kMtpCandidates + batch.offsets[row],
         kMtpCandidates + batch.offsets[row + 1] - batch.offsets[row],
         kept + row, &output[row]});
  candidates_ += count;
  return true;
}

bool Executor::GreedyMtpPredictions(std::span<ArgmaxCandidate> predictions,
                                    const sampling::SamplerState& sampler,
                                    std::span<const std::int32_t> drafts,
                                    std::string* error_msg) {
  DiagnosticPhase diagnostic(*this, DiagnosticStage::kResolve);
  const auto rows = predictions.size();
  if (drafts.size() != rows ||
      (rows > kTileDrafts &&
       rows >= std::max(options_.max_speculative, wide_rows_))) {
    AssignError(error_msg, "invalid greedy MTP verification request");
    return false;
  }
  Readback reads(*this);
  return reads.GreedyRows(VerificationLogits(), sampler, drafts,
                          predictions.data(), error_msg) &&
         reads.Flush(error_msg);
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
    std::string* error_msg) {
  DiagnosticPhase diagnostic(*this, DiagnosticStage::kResolve);
  const auto rows = output.size();
  if (rows > kTileDrafts &&
      rows >= std::max(options_.max_speculative, wide_rows_)) {
    AssignError(error_msg, "invalid compact MTP verification request");
    return false;
  }
  Readback reads(*this);
  return reads.SampledRows(VerificationLogits(), sampler, drafts, output, 0,
                           error_msg) &&
         reads.Flush(error_msg);
}

bool Executor::ReadBatch(std::span<const BatchReadback> items,
                         std::string* error_msg) {
  DiagnosticPhase diagnostic(*this, DiagnosticStage::kResolve);
  const std::size_t vocab = config().vocab_size;
  const auto limit =
      std::max(options_.max_logit_rows,
               wide_lease_.owner ? wide_lease_.rows.count : wide_rows_);
  for (const auto& item : items) {
    const auto rows = item.logits
                          ? item.rows
                          : static_cast<std::uint32_t>(item.drafts.size());
    if (rows == 0 || rows > limit || item.row > batch_rows_ ||
        rows > batch_rows_ - item.row) {
      AssignError(error_msg, "logit rows outside the completed decode batch");
      return false;
    }
    if (!item.logits &&
        (item.sampler == nullptr ||
         (item.greedy.size() != rows && item.sampled.size() != rows) ||
         (!item.greedy.empty() && !item.sampled.empty()))) {
      AssignError(error_msg, "invalid batched MTP verification request");
      return false;
    }
  }
  const auto logits_of = [&](const BatchReadback& item) {
    return batch_logits_ + std::size_t{item.row} * vocab;
  };
  const auto plain = [](const BatchReadback& item) {
    return !item.logits && !item.greedy.empty() &&
           !item.sampler->config().penalties_enabled();
  };
  Readback reads(*this);
  for (const auto& item : items)
    if (item.logits &&
        !reads.Rows(logits_of(item), item.rows, item.logits, error_msg))
      return false;
  // Plain greedy rows share one argmax over the batch rows they span; the
  // rows between them cost a few reads, each its own launch would cost a
  // launch pair.
  std::uint32_t low = batch_rows_, high = 0;
  for (const auto& item : items)
    if (plain(item)) {
      low = std::min(low, item.row);
      high = std::max(
          high, item.row + static_cast<std::uint32_t>(item.drafts.size()));
    }
  std::vector<ArgmaxCandidate> spanned;
  const bool merged = low < high && high - low <= kVerificationArgmaxRows;
  if (merged) {
    spanned.resize(high - low);
    if (!reads.Argmax(batch_logits_ + std::size_t{low} * vocab, high - low,
                      spanned.data(), error_msg))
      return false;
  }
  std::size_t kept = 0;
  for (const auto& item : items) {
    if (item.logits || (merged && plain(item)))
      continue;
    if (!item.greedy.empty()) {
      if (!reads.GreedyRows(logits_of(item), *item.sampler, item.drafts,
                            item.greedy.data(), error_msg))
        return false;
    } else {
      if (!reads.SampledRows(logits_of(item), *item.sampler, item.drafts,
                             item.sampled, kept, error_msg))
        return false;
      kept += item.sampled.size();
    }
  }
  if (!reads.Flush(error_msg))
    return false;
  for (const auto& item : items)
    if (merged && plain(item))
      std::copy_n(spanned.begin() + (item.row - low), item.greedy.size(),
                  item.greedy.begin());
  return true;
}

bool Executor::MtpForward(Session& session,
                          std::span<const std::int32_t> tokens,
                          std::int32_t hidden_row, MtpOutput output,
                          std::string* error_msg, const float* hidden_source,
                          const core::plan::LaneRows* submitting_target) {
  DiagnosticPhase diagnostic(*this, hidden_row >= 0 ? DiagnosticStage::kCatchUp
                                                    : DiagnosticStage::kDraft);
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
  if (submitting_target &&
      (submitting_target->state != &session || !submitting_target->armed() ||
       !hidden_source || hidden_row != 0 || !output.kv_only ||
       submitting_target->start != pos || n != submitting_target->count - 1)) {
    AssignError(error_msg, "stale target for draft catch-up");
    return false;
  }
  session.BeforeAppend(true, n);
  // The target already protected its snapshot rows and armed the shared epoch.
  // The draft write still protects the draft frontier at its own position.
  session.PreserveSnapshots(
      submitting_target ? submitting_target->start + submitting_target->count
                        : session.position_,
      session.mtp_.position);
  if (!submitting_target)
    ++session.mutation_epoch_;
  session.mtp_.residual_valid = false;
  session.StageInput(tokens, tokens_host_, *control_host_, hidden_row);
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

void Executor::EmbedMtpRows(unsigned rows) {
  const auto& c = config();
  const auto& emb = model_->token_embd();
  embed_tokens_(emb.data, s_.tokens, s_.mtp_embd, rows, c.hidden_size, 1,
                stream_);
  RmsNormRows(s_.mtp_embd, model_->mtp().nextn_enorm.f32(), s_.mtp_embd, rows,
              c.hidden_size, 1, c.rms_eps, stream_);
}

bool Executor::ProjectMtpRows(unsigned rows, std::string* error) {
  const auto& l = model_->mtp();
  const auto& c = config();
  // These projections determine persistent KV across prompt splits and
  // batching.
  if (!DenseBatch(l.nextn_fc_embedding, s_.mtp_embd, s_.mtp_eproj, rows,
                  error) ||
      !DenseBatch(l.nextn_fc_hidden, s_.mtp_h, s_.mtp_res, rows * c.hc_count,
                  error))
    return false;
  MtpAddEmbedding(s_.mtp_eproj, s_.mtp_res, rows, c.hidden_size, c.hc_count,
                  stream_);
  return true;
}

struct Executor::MtpPass {
  Executor& e;
  Session& session;
  std::uint32_t n, pos;
  bool token, candidates;
  std::string* error_msg;
  std::uint32_t pool_grid;
  const float* hidden_source;
  MtpTrace* trace;
  bool cache_only, draft_subset, sketch;
  const Config& c = e.config();
  const DeviceLayer& l = e.model_->mtp();
  const std::uint32_t hc_dim = c.HcDim();
  const std::size_t final_row = std::size_t{n - 1} * hc_dim;
  Scratch& s_ = e.s_;
  HcMixed mixed{};
  HcNorm xn_input{};
  MoeOutput moe_output{};
  const std::uint16_t* shared_rotated{};
  const bool last_only =
      !token && !candidates && n > 32 && e.control_host_->hidden_row >= 0;
  // Keep the final 128-column tile (and its predecessor for short tails).
  // At least 96 rows retain the wide mixer/projection arithmetic. Attention
  // still writes every KV/indexer row before the scratch view is narrowed.
  // Short catch-up also carries only its final row. Keep two rows so the
  // router and projections retain their multi-row arithmetic; the single
  // row route has a different floating-point reduction.
  const unsigned skipped = e.control_host_->hidden_row >= 0 && n > 2 &&
                                   n <= kVecBatch
                               ? n - 2
                               : (last_only&& n >= 224 ? (n - 96) / 128 * 128
                                                       : 0U);
  const unsigned tail_rows = n - skipped;
  const std::size_t tail_last =
      static_cast<std::size_t>(tail_rows - 1) * hc_dim;
  Scratch original = s_;
  ~MtpPass() {
    if (skipped)
      s_ = original;
  }
  bool copy_trace(const float* source, std::span<float> destination) {
    return destination.empty() ||
           Check(hipMemcpyAsync(destination.data(), source,
                                destination.size_bytes(), hipMemcpyDeviceToHost,
                                e.stream_),
                 "MTP trace download", error_msg);
  }
  bool upload() {
    return Check(hipMemcpyAsync(session.control_, e.control_host_,
                                sizeof(Session::Control), hipMemcpyHostToDevice,
                                e.stream_),
                 "control upload", error_msg) &&
           Check(hipMemcpyAsync(s_.tokens, e.tokens_host_,
                                n * sizeof(std::int32_t), hipMemcpyHostToDevice,
                                e.stream_),
                 "token upload", error_msg);
  }
  void embed() { e.EmbedMtpRows(n); }
  bool hidden() {
    // The hidden input: kept trunk rows from `hidden_row`, or the block's
    // own carried residual.
    const float* hidden = s_.mtp_h;
    if (hidden_source && e.control_host_->hidden_row >= 0) {
      // Eager catch-up can normalize the trunk rows directly. Graphs use the
      // device-selected source below because their hidden-row index can change
      // on replay. Neither path modifies the trunk residual.
      hidden = hidden_source +
               static_cast<std::size_t>(e.control_host_->hidden_row) * hc_dim;
    } else {
      MtpHidden(hidden_source ? hidden_source : session.mtp_.target_hidden,
                session.mtp_.h, &session.control_->hidden_row, s_.mtp_h, n,
                hc_dim, e.stream_);
    }
    // Unlike the HC mixers, this normalization spans the complete HC * H row.
    RmsNormRows(hidden, l.nextn_hnorm.f32(), s_.mtp_h, n, hc_dim, 1, c.rms_eps,
                e.stream_);
    if (trace && !copy_trace(s_.mtp_h + final_row, trace->normalized_hidden))
      return false;
    return true;
  }
  bool project() {
    return e.ProjectMtpRows(n, error_msg) &&
           (!trace || copy_trace(s_.mtp_res + final_row, trace->fused));
  }
  bool mix() {
    return e.HcMixBatch(l.hc_attn, s_.mtp_res, false, s_.mixed,
                        cache_only ? nullptr : s_.inject, n, error_msg, {},
                        &mixed);
  }
  bool cache() {
    if (e.diagnostics_active_)
      e.cycle_diagnostics_.cache_only_rows += n;
    // Known trunk rows replace the predictor residual on the next forward.
    // Only K/V and pooled indexer keys survive this catch-up.
    return e.MtpKvProjection(l, n, false, error_msg, mixed) &&
           e.StoreMtpCacheRows(l, session, n, pos, pool_grid, true, error_msg);
  }
  bool attention() {
    Session::AttentionState attn;
    attn.rope = session.vision_input_.rope();
    attn.k_cache = session.mtp_.k_cache;
    attn.v_cache = session.mtp_.v_cache;
    attn.index_k = session.mtp_.index_k;
    attn.index_capacity = session.index_capacity_;
    attn.block_k = session.mtp_.block_k;
    attn.kv_blocks = session.mtp_.kv_blocks;
    if (!e.ProjectBatchInputs(l, n, error_msg, false, mixed))
      return false;
    if (!e.Attention(
            l, attn, s_.mixed, s_.block_out, n, &session.control_->mtp_position,
            &session.control_->mtp_blocks, pos, pool_grid, session.max_context_,
            hip::attention::SparseSelection(pos + n, c.indexer_top_k),
            error_msg, last_only, true, skipped == 0, 0, nullptr,
            {.q8 = (MatrixRows(n) ? nullptr : mixed.q8)})) {
      return false;
    }
    return true;
  }
  bool tail() {
    if (skipped != 0) {
      auto tail = e.RowScratch(s_, skipped);
      // Keep the producer's inject stride: it may use vectorized partials or
      // a single quantized projection rather than e.RowScratch's scalar layout.
      tail.inject = s_.inject + static_cast<std::size_t>(skipped) * c.hc_count *
                                    mixed.inject_parts;
      s_ = tail;
      if (!e.ProjectMtpTail(l, tail_rows, error_msg))
        return false;
    }
    return true;
  }
  bool combine() {
    // A trace reads the residual before the mixer: only then is the combine
    // not left to the fused decode mixer.
    if (!e.Combine(xn_input, error_msg, s_.mtp_res, mixed.inject_parts,
                   &l.hc_ffn, tail_rows, false, {}, trace == nullptr))
      return false;
    if (trace && !copy_trace(s_.mtp_res + tail_last, trace->attention))
      return false;
    return session.CheckCancellation(error_msg);
  }
  bool ffn_mix() {
    const DeviceTensor* const shared_rotate[] = {&l.shexp_gate, &l.shexp_up};
    const bool mixed_ok =
        e.HcMix(l.hc_ffn, s_.mtp_res, s_.mixed, s_.inject, tail_rows, error_msg,
                false, false, shared_rotate, &shared_rotated, xn_input, &mixed);
    if (!mixed_ok ||
        (trace &&
         !copy_trace(
             s_.mixed + static_cast<std::size_t>(tail_rows - 1) * c.hidden_size,
             trace->ffn_input))) {
      return false;
    }
    if (skipped != 0 && tail_rows == 2) {
      // Row zero is rewritten in F32 below. Its other representations are
      // stale.
      shared_rotated = nullptr;
      static_cast<ConvertedRows&>(mixed) = {};
    }
    if (skipped != 0 && tail_rows == 2 &&
        !Check(hipMemcpyAsync(s_.mixed, s_.mixed + c.hidden_size,
                              c.hidden_size * sizeof(float),
                              hipMemcpyDeviceToDevice, e.stream_),
               "MTP tail padding", error_msg)) {
      return false;
    }
    return true;
  }
  bool experts() {
    // The discarded padding row shares the final row's routed experts, so
    // preserving multi-row arithmetic does not reread another expert set.
    return e.Moe(l, s_.mixed, s_.block_out, tail_rows, error_msg, last_only,
                 false, shared_rotated, &moe_output, mixed);
  }
  bool finish() {
    if (!e.Combine(xn_input, error_msg, s_.mtp_res, mixed.inject_parts, nullptr,
                   tail_rows, false, {}, false, moe_output))
      return false;
    if (trace &&
        !copy_trace(s_.block_out +
                        static_cast<std::size_t>(tail_rows - 1) * c.hidden_size,
                    trace->ffn_output))
      return false;
    if (trace && !copy_trace(s_.mtp_res + tail_last, trace->hidden))
      return false;
    if (trace && !trace->head.empty()) {
      if (!e.HcMix(l.nextn_head, s_.mtp_res + tail_last, s_.mixed, nullptr, 1,
                   error_msg) ||
          !copy_trace(s_.mixed, trace->head))
        return false;
    }
    const float* last = s_.mtp_res + tail_last;
    return Check(hipMemcpyAsync(session.mtp_.h, last, hc_dim * sizeof(float),
                                hipMemcpyDeviceToDevice, e.stream_),
                 "MTP hidden carry", error_msg);
  }
  bool head() {
    return e.MtpHead(session, l.nextn_head, s_.mtp_res + tail_last, token,
                     candidates, draft_subset ? &session : nullptr, error_msg,
                     sketch);
  }
};

void Executor::BindMtpPlans() {
  BindMtpBatchPlans();
  using namespace core::plan;
  using F = MtpPass;
  const KernelTable kernels{
      {"upload", FamilyKernel<&F::upload>},
      {"embed", FamilyKernel<&F::embed>},
      {"hidden", FamilyKernel<&F::hidden>},
      {"project", FamilyKernel<&F::project>},
      {"mix", FamilyKernel<&F::mix>},
      {"cache", FamilyKernel<&F::cache>},
      {"attention", FamilyKernel<&F::attention>},
      {"tail", FamilyKernel<&F::tail>},
      {"combine", FamilyKernel<&F::combine>},
      {"ffn_mix", FamilyKernel<&F::ffn_mix>},
      {"experts", FamilyKernel<&F::experts>},
      {"finish", FamilyKernel<&F::finish>},
      {"head", FamilyKernel<&F::head>},
  };
  for (unsigned key = 0; key < mtp_plans_.size(); ++key)
    mtp_plans_[key] = BuildPlan(MtpProposalPlan(key), kernels);
}
bool Executor::MtpBody(Session& session, std::uint32_t n, std::uint32_t pos,
                       bool token, bool candidates, std::string* error_msg,
                       std::uint32_t pool_grid, const float* hidden_source,
                       MtpTrace* trace, bool kv_only, bool draft_subset,
                       bool sketch) {
  const LoraPassScope scope(*this, session);
  const bool cache = kv_only && MtpCacheSupported();
  MtpPass pass{*this,      session,      n,         pos,           token,
               candidates, error_msg,    pool_grid, hidden_source, trace,
               cache,      draft_subset, sketch};
  return core::plan::ExecutePlan(
      mtp_plans_[cache ? 0 : (token || candidates ? 2 : 1)], &pass);
}

}  // namespace gufo::models::qwen4exp::rocm
