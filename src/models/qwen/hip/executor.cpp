#if defined(ENGINE_ENABLE_HIP)
#include "src/models/qwen/hip/executor.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

#include "src/core/hip/hip_utils.hpp"
#include "src/core/quant/exl3/weight_storage.hpp"
#include "src/core/speculative/sampling.hpp"
#include "src/models/qwen/hip/detail/telemetry.hpp"
#include "src/models/qwen/hip/projection_rows.hpp"

namespace gufo::hip {
namespace {

const QwenGpuModel& RequireModel(
    const std::shared_ptr<const QwenGpuModel>& model) {
  if (model == nullptr) {
    throw std::invalid_argument("Qwen GPU model must not be null");
  }
  return *model;
}

// Refuses storage formats no kernel reads, before any device allocation.
QwenExecutionPolicy RequireSupportedPolicy(QwenExecutionPolicy policy) {
  if (const auto unsupported = QwenExecutionPolicyUnsupportedReason(policy);
      !unsupported.empty())
    throw std::invalid_argument(std::string(unsupported));
  return policy;
}

[[nodiscard]] detail::HipGraphCaptureKey BuildGraphCaptureKey(
    const models::QwenModelWeights& weights, const QwenExecutionPolicy& policy,
    std::uint32_t max_context) noexcept {
  const auto& config = weights.config;
  std::uint64_t workload = BeginQwenGraphWorkloadIdentity();
  const std::uint64_t fields[] = {
      config.num_layers,
      config.hidden_size,
      config.intermediate_size,
      config.num_attention_heads,
      config.num_key_value_heads,
      config.head_dim,
      config.vocab_size,
      config.GenerationVocabSize(),
      max_context,
      1U,  // Captured decode always computes logits.
  };
  for (const std::uint64_t field : fields) {
    workload = ExtendQwenGraphWorkloadIdentity(workload, field);
  }
  for (const auto block : config.Decoder().Layers()) {
    const auto resolution = ResolveQwenLayerRouteWithReasons(
        policy, QwenExecutionMode::kDecode, !block.mixer.recurrent);
    workload = ExtendQwenGraphWorkloadIdentity(workload,
                                               resolution.plan.Fingerprint());
  }
  return {
      .execution_identity = policy.Fingerprint(),
      .workload_identity = workload,
  };
}

}  // namespace

QwenGpuExecutor::QwenGpuExecutor(
    std::shared_ptr<const QwenGpuModel> model, std::uint32_t max_context,
    QwenExecutionPolicy policy,
    std::shared_ptr<QwenSharedPassScratch> pass_scratch,
    std::shared_ptr<KvBlockPool> kv_pool)
    : model_(std::move(model)),
      weights_(RequireModel(model_).GetWeights()),
      tokenizer_(&model_->GetTokenizer()),
      policy_(RequireSupportedPolicy(policy)),
      arena_(weights_.config, max_context, policy_, std::move(pass_scratch),
             std::move(kv_pool)),
      graph_key_(BuildGraphCaptureKey(weights_, policy_, max_context)),
      h_logits_(weights_.config.vocab_size, 0.0F) {
  if (const auto* bank = model_->LoraDevice()) {
    const auto make = [&](std::size_t count) {
      return std::make_unique<QwenTermScratch>(QwenTermScratch{
          bank->MakeWorkspace(), std::vector<adapt::LoraDevice::Span>(count),
          std::vector<QwenBoundLayer>(model_->Terms().layers.size())});
    };
    term_workspace_ =
        make(QwenGpuArena::PassRows(weights_.config.context_length));
    draft_term_workspace_ = make(1);
  }
  if (weights_.exl3_storage) {
    std::size_t dense = 0;
    for (const auto& linear : weights_.exl3_storage->device)
      if (&linear != weights_.output.exl3)
        dense = std::max(dense, std::size_t{linear.k} * linear.n);
    arena_.AllocateExl3(MaxExl3InputWidth(weights_.config), dense);
  }
  batch_lanes_.resize(arena_.GetMaxBatch());
  const auto* exl = arena_.Exl3Scratch();
  const QwenProgramKey key{
      policy_.Fingerprint(),
      exl && exl->fast_input ? exl->fast_input_elements : 0,
      exl ? arena_.GetMaxBatch() : 0, arena_.d_attention_kv_f16 != nullptr,
      arena_.d_ssm_kq_scales && arena_.d_ssm_alpha_beta};
  programs_ = &model_->programs_.Get(key, [&] {
    QwenPassPrograms passes;
    for (const auto& layer : weights_.layers)
      passes.exl3.push_back(BindExl3Groups(layer, exl));
    BindDecodePlans(passes);
    BindPromptPlans(passes);
    BindBatchPlans(passes);
    BindReplayPlans(passes);
    return passes;
  });
  detail::EmitQwenExecutionPolicy(policy_.Fingerprint());
  AllocateGpuSamplingWorkspace(
      &sampling_workspace_, weights_.config.GenerationVocabSize(), max_context);
}

QwenGpuExecutor::~QwenGpuExecutor() {
  if (continuation_hooks_)
    continuation_hooks_->BeforeRelease();
  (void)hipStreamSynchronize(arena_.stream);
  for (const auto event : prefill_events_) {
    if (event)
      (void)hipEventDestroy(event);
  }
  if (d_verification_logits_ != nullptr) {
    (void)hipFree(d_verification_logits_);
  }
  if (abliteration_device_ != nullptr)
    (void)hipFree(abliteration_device_);
  for (void* p :
       {static_cast<void*>(lora_words_), static_cast<void*>(lora_t_),
        static_cast<void*>(lora_t_draft_), static_cast<void*>(lora_plain_)})
    if (p != nullptr)
      (void)hipFree(p);
  FreeGpuSamplingWorkspace(&sampling_workspace_);
}

void QwenGpuExecutor::EnsureVerificationLogits(std::size_t batch_size) {
  if (batch_size <= verification_logits_capacity_) {
    return;
  }
  if (d_verification_logits_ != nullptr) {
    HIP_CHECK(hipFree(d_verification_logits_));
    d_verification_logits_ = nullptr;
  }
  verification_logits_capacity_ = 0;
  HIP_CHECK(hipMalloc(&d_verification_logits_,
                      batch_size * weights_.config.vocab_size * sizeof(float)));
  verification_logits_capacity_ = batch_size;
}

MemoryUsage QwenGpuExecutor::EstimateMemoryUsage(
    const models::qwen::ModelConfig& config, std::uint32_t max_context,
    QwenExecutionPolicy policy, bool shared_scratch, bool shared_kv,
    std::size_t verification_rows, std::size_t capture_layers) {
  auto usage = QwenGpuArena::EstimateMemoryUsage(config, max_context, policy,
                                                 shared_scratch, shared_kv);
  usage.temporary_scratch_bytes += EstimateGpuSamplingWorkspaceBytes(
      config.GenerationVocabSize(), max_context);
  const auto rows = std::min<std::size_t>(verification_rows,
                                          QwenGpuArena::PassRows(max_context));
  const std::size_t features = rows * capture_layers * config.hidden_size;
  const std::size_t feature_rows =
      (features + config.vocab_size - 1) / config.vocab_size;
  usage.temporary_scratch_bytes +=
      std::max(rows, feature_rows) * config.vocab_size * sizeof(float);
  return usage;
}

std::size_t QwenGpuExecutor::SnapshotPayloadBytes(
    std::uint32_t valid_context) const {
  return arena_.SnapshotPayloadBytes(valid_context);
}

MemoryUsage QwenGpuExecutor::GetMemoryUsage() const {
  auto usage = arena_.GetMemoryUsage();
  usage.temporary_scratch_bytes += verification_logits_capacity_ *
                                   weights_.config.vocab_size * sizeof(float);
  usage.temporary_scratch_bytes += sampling_workspace_.SizeBytes();
  usage.temporary_scratch_bytes += vision_input_.Bytes();
  if (const auto* device = model_->LoraDevice()) {
    if (lora_words_)
      usage.request_state_bytes +=
          device->MatrixCount() * device->StackStride() * sizeof(QwenLoraWord);
    usage.temporary_scratch_bytes +=
        ((lora_t_ != nullptr) + (lora_t_draft_ != nullptr)) *
        device->ScratchFloats() * sizeof(float);
    if (lora_plain_)
      usage.temporary_scratch_bytes += std::size_t{kQwenLoraHeadRows} *
                                       weights_.config.hidden_size *
                                       sizeof(float);
  }
  return usage;
}

void QwenGpuExecutor::Reset() noexcept {
  try {
    if (continuation_hooks_)
      continuation_hooks_->BeforeReset();
  } catch (...) {
    reset_failure_ = std::current_exception();
    return;
  }
  replaying_ssm_state_ = false;
  next_token_.reset();
  h_prompt_hidden_.Clear();
  h_verification_hidden_.clear();
  h_verification_logits_.clear();
  h_last_hidden_.clear();
  last_verification_rows_ = 0;
  last_hidden_offset_ = 0;
  try {
    arena_.Reset();
    if (continuation_hooks_)
      continuation_hooks_->AfterReset();
    reset_failure_ = nullptr;
  } catch (...) {
    reset_failure_ = std::current_exception();
  }
  decode_graph_.Reset();
}

void QwenGpuExecutor::ConfigureAbliteration(
    std::shared_ptr<const adapt::AbliterationSettings> settings,
    bool state_reset) {
  const auto* profile = model_->Abliteration();
  if (settings && profile == nullptr)
    throw std::invalid_argument("abliteration profile is not loaded");
  if (settings ? abliteration_ && abliteration_->identity == settings->identity
               : !abliteration_)
    return;
  if (settings && !adapt::AbliterationSettingsFit(*profile, *settings))
    throw std::invalid_argument("abliteration settings do not fit the profile");
  // A failed reset is rethrown by the next operation (CheckReset).
  if (!state_reset)
    Reset();
  if (settings) {
    const auto words = settings->DeviceWords();
    const auto bytes = words.size() * sizeof(float);
    if (abliteration_device_ == nullptr) {
      void* data = nullptr;
      if (hipMalloc(&data, bytes) != hipSuccess)
        throw std::runtime_error("abliteration settings allocation failed");
      abliteration_device_ = static_cast<float*>(data);
    }
    // In place, after every queued pass of this session's stream; a captured
    // decode graph reads the new values at its next launch. Batched passes
    // run on the coordinator's stream: this relies on a slot never being
    // reconfigured while it is part of an in-flight batch.
    if (hipMemcpyAsync(abliteration_device_, words.data(), bytes,
                       hipMemcpyHostToDevice, arena_.stream) != hipSuccess ||
        hipStreamSynchronize(arena_.stream) != hipSuccess)
      throw std::runtime_error("abliteration settings upload failed");
  }
  // The captured decode graph contains the projections only while ON, and
  // the residual projections only with nonzero residual strengths (Reset
  // above has usually dropped it already; the graph key also carries both).
  if (!settings || !abliteration_ ||
      settings->ResidualActive() != abliteration_->ResidualActive())
    decode_graph_.Reset();
  abliteration_ = std::move(settings);
}

void QwenGpuExecutor::ConfigureLora(
    std::shared_ptr<const adapt::SessionLoras> loras, bool state_reset) {
  if (loras && loras->empty())
    loras = nullptr;
  const auto* device = model_->LoraDevice();
  if (loras && device == nullptr)
    throw std::invalid_argument("no LoRA adapters are loaded (--lora)");
  if (loras ? lora_ && lora_->identity == loras->identity : !lora_)
    return;
  std::vector<bool> mask;
  std::vector<QwenLoraWord> words;
  if (loras)
    words = device->Words(*loras, &mask);
  auto selected = model_->Terms().Selection(mask);
  // A failed reset is rethrown by the next operation (CheckReset).
  if (!state_reset)
    Reset();
  if (loras) {
    const auto allocate = [](auto** target, std::size_t count) {
      if (*target != nullptr)
        return;
      void* data = nullptr;
      if (hipMalloc(&data, std::max<std::size_t>(1, count) *
                               sizeof(**target)) != hipSuccess)
        throw std::runtime_error("LoRA scratch allocation failed");
      *target = static_cast<std::remove_reference_t<decltype(**target)>*>(data);
    };
    const std::size_t t_floats = device->ScratchFloats();
    allocate(&lora_words_, words.size());
    allocate(&lora_t_, t_floats);
    allocate(&lora_t_draft_, t_floats);
    if (weights_.head_in_rotation)
      allocate(&lora_plain_,
               std::size_t{kQwenLoraHeadRows} * weights_.config.hidden_size);
    // In place, after every queued pass of this session's stream; a captured
    // decode graph reads the new words at its next launch. Batched passes
    // run on the coordinator's stream: as ConfigureAbliteration, a slot is
    // never reconfigured while it is part of an in-flight batch.
    if (hipMemcpyAsync(lora_words_, words.data(),
                       words.size() * sizeof(QwenLoraWord),
                       hipMemcpyHostToDevice, arena_.stream) != hipSuccess ||
        hipStreamSynchronize(arena_.stream) != hipSuccess)
      throw std::runtime_error("LoRA words upload failed");
  }
  if (selected != term_selection_ || bool(loras) != bool(lora_)) {
    ++lora_mask_identity_;
    decode_graph_.Reset();
  }
  lora_ = std::move(loras);
  term_selection_ = std::move(selected);
}

QwenTerms QwenGpuExecutor::LoraPass(hipStream_t stream) const {
  if (!lora_)
    return {};
  auto& scratch = *term_workspace_;
  scratch.spans.front() = {std::numeric_limits<std::uint32_t>::max(),
                           lora_words_};
  return {model_->LoraDevice(),
          &scratch,
          term_selection_,
          std::span(scratch.spans).first(1),
          lora_t_,
          stream ? stream : arena_.stream};
}
bool QwenGpuExecutor::AdaptsHead() const noexcept {
  return lora_ &&
         !term_selection_[0][static_cast<unsigned>(QwenSite::kHead)]->empty();
}
void QwenGpuExecutor::AddDraftHeadLora(const float* x, float* logits,
                                       unsigned rows,
                                       hipStream_t stream) const {
  if (!AdaptsHead() || !rows)
    return;
  auto& scratch = *draft_term_workspace_;
  scratch.spans.front() = {rows, lora_words_};
  const QwenTerms pass{model_->LoraDevice(), &scratch,
                       term_selection_,      std::span(scratch.spans).first(1),
                       lora_t_draft_,        stream};
  pass.Run(QwenSite::kHead, adapt::kGlobalLayer, x, weights_.config.hidden_size,
           {{logits, weights_.config.vocab_size}}, rows);
}

std::unique_ptr<QwenGpuSnapshot> QwenGpuExecutor::SaveSnapshot(
    std::uint32_t valid_context) {
  CheckReset();
  auto snapshot = arena_.SaveSnapshot(valid_context);
  snapshot->vision_layout_ = vision_input_.layout().Prefix(valid_context);
  return snapshot;
}

void QwenGpuExecutor::ConfigureVision(
    std::shared_ptr<const models::qwen::vision::Prompt> prompt,
    std::shared_ptr<models::qwen::vision::Encoder> encoder) {
  CheckReset();
  const auto* previous = vision_input_.rope();
  if (prompt)
    prompt->rope.Validate(arena_.GetMaxContext());
  vision_input_.Configure(std::move(prompt), std::move(encoder), arena_.stream);
  if (previous != vision_input_.rope())
    decode_graph_.Reset();
}

void QwenGpuExecutor::RestoreSnapshot(const QwenGpuSnapshot& snapshot) {
  CheckReset();
  models::qwen::ContinuationRestore restore(continuation_hooks_);
  replaying_ssm_state_ = false;
  next_token_.reset();
  h_prompt_hidden_.Clear();
  h_verification_hidden_.clear();
  h_verification_logits_.clear();
  h_last_hidden_.clear();
  last_verification_rows_ = 0;
  last_hidden_offset_ = 0;
  arena_.RestoreSnapshot(snapshot);
  vision_input_.RestoreLayout(snapshot.vision_layout_, arena_.stream);
  decode_graph_.Reset();
  restore.Commit(snapshot.ValidContext());
}

void QwenGpuExecutor::RestoreCompactSnapshot(
    std::span<const std::uint8_t> payload,
    std::uint32_t expected_valid_context) {
  CheckReset();
  models::qwen::ContinuationRestore restore(continuation_hooks_);
  replaying_ssm_state_ = false;
  next_token_.reset();
  h_prompt_hidden_.Clear();
  h_verification_hidden_.clear();
  h_verification_logits_.clear();
  h_last_hidden_.clear();
  last_verification_rows_ = 0;
  last_hidden_offset_ = 0;
  arena_.RestoreCompactSnapshot(payload, expected_valid_context);
  vision_input_.RestoreLayout(QwenGpuSnapshot::ReadRopeLayout(payload),
                              arena_.stream);
  decode_graph_.Reset();
  restore.Commit(expected_valid_context);
}

void QwenGpuExecutor::SaveState(std::uint32_t valid_context) {
  CheckReset();
  replaying_ssm_state_ = false;
  arena_.SaveState(valid_context);
  if (arena_.BeginSsmReplayCapture()) {
    decode_graph_.Reset();
  }
  if (continuation_hooks_)
    continuation_hooks_->AfterSaveState();
}

void QwenGpuExecutor::RestoreState() {
  CheckReset();
  models::qwen::ContinuationRestore restore(continuation_hooks_, true);
  if (arena_.IsSsmReplayCaptureActive())
    arena_.DisableSsmReplayCapture();
  arena_.RestoreState();
  replaying_ssm_state_ = true;
  restore.Commit(arena_.saved_context_);
  if (continuation_hooks_)
    continuation_hooks_->AfterSaveState();
}

void QwenGpuExecutor::FinishVerification() {
  CheckReset();
  arena_.DisableSsmReplayCapture();
  if (continuation_hooks_)
    continuation_hooks_->AfterFinishVerification();
}

struct QwenGpuExecutor::ReplayFrame {
  QwenGpuArena& arena;
  const models::QwenModelWeights& weights;
  QwenGpuScratchView scratch;
  QwenRecurrentStateIo recurrent_state;
  unsigned position, count;
  void stage(const core::plan::BoundLaunch& op) {
    const auto& config = weights.config;
    const std::size_t qkv = config.SsmQkvSize();
    const std::size_t heads = config.ssm_time_step_rank;
    for (std::uint32_t offset = 0; offset < count;) {
      const auto start = position + offset;
      const auto rows =
          std::min(count - offset,
                   static_cast<std::uint32_t>(arena.replay_rows_ -
                                              (start % arena.replay_rows_)));
      const auto copy = [&](float* destination, const float* source,
                            std::size_t width) {
        HIP_CHECK(hipMemcpyAsync(destination + offset * width, source,
                                 rows * width * sizeof(float),
                                 hipMemcpyDeviceToDevice, arena.stream));
      };
      const auto input = arena.GetReplayInputs(op.layer, start);
      copy(scratch.ssm.qkv.data(), input.qkv, qkv);
      copy(scratch.ssm.alpha.data(), input.alpha, heads);
      copy(scratch.ssm.beta.data(), input.beta, heads);
      offset += rows;
    }
  }
  template<bool Staged>
  void recurrence(const core::plan::BoundLaunch& op) {
    const auto& config = weights.config;
    const auto& layer = weights.layers[op.layer];
    auto layer_state = recurrent_state;
    for (std::uint32_t offset = 0; offset < count;) {
      const auto start = position + offset;
      const auto until_wrap = static_cast<std::uint32_t>(
          arena.replay_rows_ - (start % arena.replay_rows_));
      const auto rows =
          Staged
              ? count
              : std::min({count - offset, until_wrap,
                          static_cast<std::uint32_t>(arena.GetScratchRows())});
      const auto input = Staged
                             ? recurrent::ReplayInputs{scratch.ssm.qkv.data(),
                                                       scratch.ssm.alpha.data(),
                                                       scratch.ssm.beta.data()}
                             : arena.GetReplayInputs(op.layer, start);
      LaunchSSMConvRecurrenceRows(
          input.qkv, static_cast<const float*>(layer.ssm_conv1d.data),
          layer_state, scratch.ssm.conv_out.data(), input.alpha, input.beta,
          static_cast<const float*>(layer.ssm_a.data),
          static_cast<const float*>(layer.ssm_dt.data), nullptr, nullptr,
          nullptr, config.SsmLayerIndex(op.layer), config.SsmQkvSize(),
          config.ssm_group_count, config.ssm_time_step_rank,
          config.ssm_state_size, config.SsmValueSize(), rows,
          config.ssm_time_step_rank, config.ssm_inner_size, arena.stream, {},
          arena.GetRecurrentStateStorage());
      layer_state = layer_state.Continued();
      offset += rows;
    }
  }
};

void QwenGpuExecutor::BindReplayPlans(QwenPassPrograms& plans) {
  using namespace core::plan;
  using F = ReplayFrame;
  const KernelTable table{
      {"StageRows", FamilyKernel<&F::stage>},
      {"StagedRecurrence", FamilyKernel<&F::recurrence<true>>},
      {"Recurrence", FamilyKernel<&F::recurrence<false>>}};
  for (bool staged : {false, true})
    plans.replay[staged] = BuildPlan(
        models::qwen::ReplayList(weights_.config.Decoder(), staged), table);
}
void QwenGpuExecutor::ReplaySsmState(std::uint32_t position,
                                     std::uint32_t count) {
  const PassScratchLease lease(*this, false);
  // A wrapped FP16 replay stages its rows so the state is rounded once, as in
  // verification.
  const bool staged =
      arena_.GetRecurrentStateStorage() == QwenRecurrentStateStorage::kFp16 &&
      count <= arena_.GetScratchRows() &&
      position % arena_.replay_rows_ + count > arena_.replay_rows_;
  ReplayFrame frame{
      arena_,   weights_, arena_.GetScratchView(), arena_.BeginRecurrentWrite(),
      position, count};
  core::plan::ExecutePlan(programs_->replay[staged], &frame);
}

std::span<const float> QwenGpuExecutor::CopyLastLogits() {
  CheckReset();
  auto scratch = arena_.GetScratchView();
  HIP_CHECK(hipMemcpyAsync(h_logits_.data(), scratch.decode.logits.data(),
                           h_logits_.size() * sizeof(float),
                           hipMemcpyDeviceToHost, arena_.stream));
  HIP_CHECK(hipStreamSynchronize(arena_.stream));
  return h_logits_;
}

tokenization::TokenId QwenGpuExecutor::SampleLastLogits(
    sampling::SamplerState& sampler) {
  CheckReset();
  if (sampler.NeedsConstraintMask())
    return sampler.Sample(
        CopyLastLogits().first(weights_.config.GenerationVocabSize()));
  auto parameters = PrepareGpuSamplingParameters(sampler);
  if (sampler.config().uses_random_sampling()) {
    parameters.uniform = sampler.Uniform();
  }

  auto scratch = arena_.GetScratchView();
  auto* const d_out_token = scratch.decode.sampled_token.data();
  LaunchGPUSampling(scratch.decode.logits.data(), d_out_token,
                    weights_.config.GenerationVocabSize(), parameters,
                    sampler.penalties().data(), sampler.penalties().size(),
                    &sampling_workspace_, arena_.stream);

  tokenization::TokenId token = 0;
  HIP_CHECK(hipMemcpyAsync(&token, d_out_token, sizeof(token),
                           hipMemcpyDeviceToHost, arena_.stream));
  HIP_CHECK(hipStreamSynchronize(arena_.stream));
  return CheckedSampleToken(token, weights_.config.GenerationVocabSize());
}

tokenization::TokenId QwenGpuExecutor::SampleCachedLogits(
    std::span<const float> logits, sampling::SamplerState& sampler) {
  CheckReset();
  if (logits.size() != weights_.config.vocab_size)
    throw std::invalid_argument(
        "cached Qwen frontier has the wrong vocabulary");
  if (sampler.NeedsConstraintMask())
    return sampler.Sample(logits.first(weights_.config.GenerationVocabSize()));
  auto scratch = arena_.GetScratchView();
  HIP_CHECK(hipMemcpyAsync(scratch.decode.logits.data(), logits.data(),
                           logits.size_bytes(), hipMemcpyHostToDevice,
                           arena_.stream));
  if (continuation_hooks_)
    continuation_hooks_->AfterLogits();
  return SampleLastLogits(sampler);
}

GpuSamplingParameters QwenGpuExecutor::PrepareGpuSamplingParameters(
    const sampling::SamplerState& sampler) {
  const auto& config = sampler.config();
  // The offset at this sampler's position: zero while a reply reasons under
  // the answer scope. Each verification row samples with its own state.
  const double han_bias = sampler.han_bias();

  return GpuSamplingParameters{
      .temperature = config.temperature,
      .top_k = config.top_k,
      .top_p = config.top_p,
      .min_p = config.min_p,
      .min_keep = config.min_keep,
      .repeat_penalty = config.repeat_penalty,
      .frequency_penalty = config.frequency_penalty,
      .presence_penalty = config.presence_penalty,
      .han_tokens = han_bias != 0
                        ? han_tokens_.Get(config.han_tokens,
                                          weights_.config.GenerationVocabSize(),
                                          arena_.stream)
                        : nullptr,
      .han_bias = static_cast<float>(han_bias),
      // This position's phase offsets, as for the Han offset above.
      .logit_bias = logit_bias_.Row(
          sampler, weights_.config.GenerationVocabSize(), arena_.stream),
  };
}

tokenization::TokenId QwenGpuExecutor::SampleVerificationLogits(
    std::size_t row, sampling::SamplerState& sampler) {
  CheckReset();
  if (row >= last_verification_rows_ || d_verification_logits_ == nullptr) {
    throw std::out_of_range("Qwen verification logit row is unavailable");
  }
  if (sampler.NeedsConstraintMask())
    return sampler.Sample(CopyVerificationLogits(row).first(
        weights_.config.GenerationVocabSize()));
  auto parameters = PrepareGpuSamplingParameters(sampler);
  if (sampler.config().uses_random_sampling()) {
    parameters.uniform = sampler.Uniform();
  }
  auto scratch = arena_.GetScratchView();
  auto* const d_out_token = scratch.decode.sampled_token.data();
  LaunchGPUSampling(d_verification_logits_ + (row * weights_.config.vocab_size),
                    d_out_token, weights_.config.GenerationVocabSize(),
                    parameters, sampler.penalties().data(),
                    sampler.penalties().size(), &sampling_workspace_,
                    arena_.stream);

  tokenization::TokenId token = 0;
  HIP_CHECK(hipMemcpyAsync(&token, d_out_token, sizeof(token),
                           hipMemcpyDeviceToHost, arena_.stream));
  HIP_CHECK(hipStreamSynchronize(arena_.stream));
  return CheckedSampleToken(token, weights_.config.GenerationVocabSize());
}

core::speculative::SampledVerificationResult
QwenGpuExecutor::VerifySampledToken(
    std::size_t row, tokenization::TokenId draft_token,
    std::span<const tokenization::TokenId> draft_candidate_ids,
    std::span<const float> draft_candidate_probabilities,
    double draft_token_probability, sampling::SamplerState& sampler) {
  CheckReset();
  if (row >= last_verification_rows_ || d_verification_logits_ == nullptr) {
    throw std::out_of_range("Qwen verification logit row is unavailable");
  }
  if (draft_candidate_ids.empty() ||
      draft_candidate_ids.size() != draft_candidate_probabilities.size() ||
      !std::isfinite(draft_token_probability) ||
      draft_token_probability <= 0.0 || draft_token_probability > 1.0) {
    throw std::invalid_argument(
        "Qwen sampled verification proposal is malformed");
  }

  if (sampler.NeedsConstraintMask()) {
    const auto target = sampler.Distribution(CopyVerificationLogits(row).first(
        weights_.config.GenerationVocabSize()));
    auto result = core::speculative::VerifySampledProposal(
        target, draft_token, draft_candidate_ids, draft_candidate_probabilities,
        draft_token_probability, sampler);
    if (result.accepted)
      sampler.Accept(draft_token);
    return result;
  }

  auto parameters = PrepareGpuSamplingParameters(sampler);
  const double acceptance_uniform = sampler.Uniform();
  const std::uint64_t residual_rng_checkpoint = sampler.rng_state();
  const double residual_uniform = sampler.Uniform();

  auto scratch = arena_.GetScratchView();
  auto* const d_out_token = scratch.decode.sampled_token.data();
  LaunchGPUSpeculativeSampling(
      d_verification_logits_ + (row * weights_.config.vocab_size), d_out_token,
      sampling_workspace_.speculative_accepted,
      weights_.config.GenerationVocabSize(), parameters, draft_token,
      static_cast<float>(draft_token_probability), draft_candidate_ids.data(),
      draft_candidate_probabilities.data(), draft_candidate_ids.size(),
      acceptance_uniform, residual_uniform, sampler.penalties().data(),
      sampler.penalties().size(), &sampling_workspace_, arena_.stream);

  core::speculative::SampledVerificationResult result;
  std::uint32_t accepted = 0;
  HIP_CHECK(hipMemcpyAsync(&result.token, d_out_token, sizeof(result.token),
                           hipMemcpyDeviceToHost, arena_.stream));
  HIP_CHECK(hipMemcpyAsync(&accepted, sampling_workspace_.speculative_accepted,
                           sizeof(accepted), hipMemcpyDeviceToHost,
                           arena_.stream));
  HIP_CHECK(hipStreamSynchronize(arena_.stream));
  if (result.token >= weights_.config.GenerationVocabSize() || accepted > 1)
    throw std::runtime_error(
        "target logit distribution contains no finite values");
  result.accepted = accepted != 0U;
  if (result.accepted) {
    // Lossless rejection sampling consumes a residual draw only when the
    // proposal is rejected. The GPU receives it eagerly so acceptance remains
    // a single synchronization, then restores the exact host RNG state here.
    sampler.SetRngState(residual_rng_checkpoint);
    sampler.Accept(draft_token);
  }
  return result;
}

std::span<const float> QwenGpuExecutor::CopyVerificationLogits(
    std::size_t row) {
  CheckReset();
  if (row >= last_verification_rows_ || d_verification_logits_ == nullptr) {
    throw std::out_of_range("Qwen verification logit row is unavailable");
  }
  HIP_CHECK(hipMemcpyAsync(
      h_logits_.data(),
      d_verification_logits_ + (row * weights_.config.vocab_size),
      h_logits_.size() * sizeof(float), hipMemcpyDeviceToHost, arena_.stream));
  HIP_CHECK(hipStreamSynchronize(arena_.stream));
  return h_logits_;
}

void QwenGpuExecutor::ReservePromptHiddenCapture(
    std::size_t layer_count, cache::ResourceLedger* ledger) {
  const std::size_t bound = std::size_t{GetMaxPromptBatch()} * layer_count *
                            weights_.config.hidden_size;
  h_prompt_hidden_.Reserve(bound, bound, ledger);
}

void QwenGpuExecutor::SetPromptHiddenCapture(
    bool enabled, std::span<const std::uint32_t> target_layer_ids) {
  capture_prompt_hidden_ = enabled;
  h_prompt_hidden_.Clear();
  h_verification_hidden_.clear();
  h_verification_logits_.clear();
  arena_.SetTargetLayerCapture(enabled ? target_layer_ids
                                       : std::span<const std::uint32_t>{});
}

void QwenGpuExecutor::ReturnPassScratch() noexcept {
  const std::size_t hidden = weights_.config.hidden_size;
  // Only the last row survives a pass: CopyLastHidden reads it, while the
  // next decode or verification overwrites its own hidden rows. Normalize
  // it to row zero before releasing the shared scratch to another session.
  LogCleanupError(hipMemcpyAsync(
      arena_.GetOwnHidden(), arena_.d_hidden + last_hidden_offset_,
      hidden * sizeof(float), hipMemcpyDeviceToDevice, arena_.stream));
  last_hidden_offset_ = 0;
  arena_.EndPassScratch();
}

std::span<const float> QwenGpuExecutor::CopyLastHidden() {
  CheckReset();
  const std::size_t hidden_size = weights_.config.hidden_size;
  const std::size_t target_layer_count = arena_.GetTargetLayerCapture().size();
  if (target_layer_count > 0) {
    h_last_hidden_.resize(target_layer_count * hidden_size);
    HIP_CHECK(hipMemcpyAsync(h_last_hidden_.data(),
                             arena_.d_target_layer_features,
                             h_last_hidden_.size() * sizeof(float),
                             hipMemcpyDeviceToHost, arena_.stream));
  } else {
    h_last_hidden_.resize(hidden_size);
    auto scratch = arena_.GetScratchView(arena_.GetScratchRows());
    HIP_CHECK(hipMemcpyAsync(h_last_hidden_.data(),
                             scratch.decode.hidden.data() + last_hidden_offset_,
                             hidden_size * sizeof(float), hipMemcpyDeviceToHost,
                             arena_.stream));
  }
  HIP_CHECK(hipStreamSynchronize(arena_.stream));
  return h_last_hidden_;
}

std::vector<tokenization::TokenId> QwenGpuExecutor::Generate(
    std::span<const tokenization::TokenId> prompt_tokens,
    const models::GenerationOptions& options,
    const std::function<bool(tokenization::TokenId, std::string_view)>&
        on_token) {
  Reset();
  return GenerateFromPrefix(prompt_tokens, 0, options, on_token);
}

std::vector<tokenization::TokenId> QwenGpuExecutor::GenerateFromPrefix(
    std::span<const tokenization::TokenId> prompt_tokens,
    std::size_t cached_prefix_tokens, const models::GenerationOptions& options,
    const std::function<bool(tokenization::TokenId, std::string_view)>&
        on_token) {
  CheckReset();
  std::vector<tokenization::TokenId> output_tokens;
  if (prompt_tokens.empty()) {
    return output_tokens;
  }
  if (cached_prefix_tokens > prompt_tokens.size()) {
    throw std::invalid_argument(
        "cached Qwen prefix exceeds the rendered prompt");
  }

  tokenization::TokenId next_token = 0;
  if (cached_prefix_tokens < prompt_tokens.size()) {
    next_token =
        ForwardPromptBatch(prompt_tokens.subspan(cached_prefix_tokens),
                           static_cast<std::uint32_t>(cached_prefix_tokens));
  } else if (next_token_.has_value()) {
    next_token = *next_token_;
  } else {
    throw std::logic_error("Qwen retained prefix has no next-token frontier");
  }

  std::size_t cur_pos = prompt_tokens.size();
  sampling::SamplerState sampler(options.sampling, prompt_tokens);
  if (!options.sampling.can_use_unmodified_argmax()) {
    next_token = SampleLastLogits(sampler);
  }

  // 2. Auto-regressive decode generation loop
  while (output_tokens.size() < options.max_new_tokens) {
    if (tokenizer_->IsStopToken(next_token)) {
      break;
    }

    output_tokens.push_back(next_token);
    sampler.Accept(next_token);
    if (on_token) {
      const auto piece = tokenizer_->DecodeToken(next_token);
      if (!on_token(next_token, piece)) {
        break;
      }
    }

    next_token = ForwardToken(next_token, static_cast<std::uint32_t>(cur_pos));
    if (!options.sampling.can_use_unmodified_argmax()) {
      next_token = SampleLastLogits(sampler);
    }
    ++cur_pos;
  }

  next_token_ = next_token;
  return output_tokens;
}

}  // namespace gufo::hip
#endif  // defined(ENGINE_ENABLE_HIP)
