#if defined(ENGINE_ENABLE_HIP)
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "src/core/hip/allocate_or_throw.hpp"
#include "src/core/hip/hip_utils.hpp"
#include "src/core/quant/exl3/projection.hpp"
#include "src/families/decoder/operands.hpp"
#include "src/families/qwen/dflash/executor.hpp"
#include "src/families/qwen/dflash/plan.hpp"
#include "src/families/qwen/vision/token_ops.hpp"
#include "src/kernels/rocm/attention/window.hpp"
#include "src/kernels/rocm/embedding/lookup_ops.hpp"
#include "src/kernels/rocm/gemm/projection_ops.hpp"
#include "src/kernels/rocm/kv/store.hpp"
#include "src/kernels/rocm/norm/projection_ops.hpp"
#include "src/kernels/rocm/rotation/ops.hpp"
#include "src/kernels/rocm/speculative/dflash.hpp"

namespace gufo::hip {
namespace {

struct BatchCompletion {
  hipStream_t stream;
  bool completed{false};

  ~BatchCompletion() {
    if (!completed)
      (void)hipStreamSynchronize(stream);
  }
};

// One reusable allocation belongs to the coordinating executor. Nothing in
// this workspace is committed request state.
struct BlockWorkspace {
  BlockWorkspace() = default;
  BlockWorkspace(float* storage, std::size_t rows,
                 const speculative::DFlashDecoderConfig& config,
                 const speculative::QwenDFlashConfig& draft) {
    const auto take = [&](std::size_t elements) {
      elements_ = (elements_ + 63U) & ~std::size_t{63U};
      float* pointer = storage != nullptr ? storage + elements_ : nullptr;
      elements_ += elements;
      return pointer;
    };
    const auto hidden_size = config.hidden_size;
    const auto kv_size =
        static_cast<std::size_t>(config.num_key_value_heads) * config.head_dim;
    const auto dynamic_size =
        2U * draft.conv_kernel_size * (hidden_size / draft.conv_group_size);
    hidden = take(rows * hidden_size);
    normed = take(rows * hidden_size);
    conv = take(rows * hidden_size);
    dynamic = take(rows * dynamic_size);
    query = take(rows * config.AttentionSize());
    key = take(rows * kv_size);
    value = take(rows * kv_size);
    attention = take(rows * config.AttentionSize());
    projected = take(rows * hidden_size);
    gate = take(rows * config.intermediate_size);
    up = take(rows * config.intermediate_size);
    down = take(rows * hidden_size);
    logits = take(rows * config.vocab_size);
    selector = take(rows * draft.selector_rank);
    tokens = reinterpret_cast<std::uint32_t*>(take(rows));
    static_assert(sizeof(kernels::DFlashSelectorSequence) % sizeof(float) == 0);
    sequences = reinterpret_cast<kernels::DFlashSelectorSequence*>(
        take(rows * (sizeof(kernels::DFlashSelectorSequence) / sizeof(float))));
    uniforms = take(rows);
    candidates =
        reinterpret_cast<std::uint32_t*>(take(rows * draft.selector_top_k));
    probabilities = take(rows * draft.selector_top_k);
    confidences = take(rows);
    const auto partials =
        kernels::DFlashSelectorScratchElements(config.vocab_size);
    // The FFN buffers are dead before selection. Reuse them for independent
    // top-k rows instead of reserving another batch-sized allocation.
    partial_scores =
        partials <= config.intermediate_size ? gate : take(rows * partials);
    partial_ids = reinterpret_cast<std::uint32_t*>(
        partials <= config.intermediate_size ? up : take(rows * partials));
  }

  [[nodiscard]] std::size_t Bytes() const { return elements_ * sizeof(float); }

  kernels::DFlashSelectorSequence* sequences;
  float *hidden, *normed, *conv, *dynamic, *query, *key, *value, *attention;
  float *projected, *gate, *up, *down, *logits, *selector;
  std::uint32_t *tokens, *candidates, *partial_ids;
  float *uniforms, *probabilities, *confidences, *partial_scores;

private:
  std::size_t elements_{0};
};

}  // namespace

std::size_t QwenDFlashGpuExecutor::BatchScratchBytes(
    const QwenDFlashGpuModel& model, std::size_t rows) {
  return BlockWorkspace(nullptr, std::bit_ceil(rows), model.GetConfig(),
                        model.GetDFlashConfig())
      .Bytes();
}

void QwenDFlashGpuExecutor::InjectTargetContextBatch(
    std::span<const QwenDFlashContextRequest> requests,
    QwenDFlashContextRequest::Source source) {
  if (requests.empty() || requests.front().executor == nullptr)
    throw std::invalid_argument("DFlash2 context batch requires a coordinator");
  auto& coordinator = *requests.front().executor;
  const bool device = source == QwenDFlashContextRequest::Source::kSharedDevice;
  const auto& config = coordinator.model_->GetConfig();
  const auto feature_width = coordinator.GetTargetFeaturesSize();
  std::vector<ContextRows> lanes;
  lanes.reserve(requests.size());
  std::size_t rows = 0;
  for (std::size_t index = 0; index < requests.size(); ++index) {
    const auto& request = requests[index];
    const auto* executor = request.executor;
    if (executor == nullptr || executor->model_ != coordinator.model_ ||
        (device ? executor->stream_ != coordinator.stream_ || request.trace
                : request.position != executor->injected_context_len_) ||
        request.position > executor->max_context_ ||
        request.features.size() % feature_width != 0 ||
        request.features.size() / feature_width >
            executor->max_context_ - request.position)
      throw std::invalid_argument(
          "DFlash2 context batch has an invalid request");
    for (std::size_t previous = 0; previous < index; ++previous) {
      if (requests[previous].executor == executor)
        throw std::invalid_argument("DFlash2 context batch repeats a session");
    }
    executor->CheckContinuation();
    const auto count =
        static_cast<unsigned>(request.features.size() / feature_width);
    lanes.push_back(
        {*request.executor, request.position, count, rows, request.trace});
    rows += count;
  }
  if (rows == 0)
    return;
  if (requests.size() == 1 || rows > coordinator.injection_capacity_ ||
      config.head_dim > 256) {
    for (std::size_t index = 0; index < requests.size(); ++index) {
      const auto& request = requests[index];
      const auto count = lanes[index].count;
      const auto ok =
          device
              ? request.executor->InjectTargetContextDevice(
                    request.features.data(), request.position, count)
              : request.executor->InjectTargetContext(
                    request.features, request.position, count, request.trace);
      if (!ok)
        throw std::runtime_error("DFlash2 context injection failed");
    }
    return;
  }
  const auto stream = coordinator.stream_;
  if (!device)
    for (const auto& request : requests)
      HIP_CHECK(hipStreamSynchronize(request.executor->stream_));
  BatchCompletion completion{stream};
  for (std::size_t index = 0; index < requests.size(); ++index) {
    if (lanes[index].count == 0)
      continue;
    HIP_CHECK(hipMemcpyAsync(
        coordinator.d_target_features_ + lanes[index].first * feature_width,
        requests[index].features.data(), requests[index].features.size_bytes(),
        device ? hipMemcpyDeviceToDevice : hipMemcpyHostToDevice, stream));
  }
  coordinator.ProjectTargetContext(coordinator.d_target_features_, rows, lanes);
  if (!device)
    HIP_CHECK(hipStreamSynchronize(stream));
  completion.completed = true;
  for (const auto& lane : lanes) {
    if (!lane.count)
      continue;
    auto& executor = lane.executor;
    if (lane.position != executor.injected_context_len_)
      executor.history_floor_ = lane.position;
    executor.injected_context_len_ = lane.position + lane.count;
  }
}

struct QwenDFlashGpuExecutor::ProposalPass {
  QwenDFlashGpuExecutor& coordinator;
  std::span<const QwenDFlashBlockRequest> requests;
  std::span<const std::size_t> offsets;
  std::span<const std::uint32_t> counts;
  BlockWorkspace& scratch;
  std::span<kernels::DFlashSelectorSequence> sequences;
  std::size_t rows, proposal_rows;
  const speculative::DFlashDecoderConfig& config =
      coordinator.model_->GetConfig();
  const speculative::QwenDFlashConfig& draft =
      coordinator.model_->GetDFlashConfig();
  const speculative::QwenDFlashWeights& weights =
      coordinator.model_->GetWeights();
  hipStream_t stream = coordinator.stream_;
  std::size_t hidden_size = config.hidden_size;
  std::size_t intermediate_size = config.intermediate_size;
  std::size_t query_size = config.AttentionSize();
  std::size_t kv_size =
      static_cast<std::size_t>(config.num_key_value_heads) * config.head_dim;
  std::size_t dynamic_size =
      2U * draft.conv_kernel_size * (hidden_size / draft.conv_group_size);

  void emit(std::string_view name, const float* source, std::size_t width,
            bool proposals_only = false) const {
    for (std::size_t index = 0; index < requests.size(); ++index) {
      const auto offset = offsets[index] - (proposals_only ? index : 0);
      const auto count = counts[index] + (proposals_only ? 0U : 1U);
      TraceTensor(requests[index].trace, name, source + offset * width,
                  count * width, stream);
    }
  }
  void project(const core::weights::TensorRef& weight, const float* input,
               float* output, std::size_t output_size, std::size_t input_size,
               std::size_t count) {
    coordinator.RunBlockGemm(weight, input, output, count, output_size,
                             input_size, requests.size() > 1);
  }
  void convolve(const float* input, const float* base,
                std::uint32_t direction) {
    for (std::size_t index = 0; index < requests.size(); ++index) {
      const auto offset = offsets[index];
      kernels::LaunchDFlashGroupedDynamicConv(
          input + offset * hidden_size, scratch.dynamic + offset * dynamic_size,
          base, scratch.conv + offset * hidden_size, counts[index] + 1U,
          hidden_size, draft.conv_kernel_size, draft.conv_group_size, direction,
          stream);
    }
  }
  const bool tracing = std::ranges::any_of(
      requests, [](const auto& r) { return bool(r.trace); });
  void stage(unsigned i, std::string_view name, const float* source,
             std::size_t width) {
    if (tracing)
      emit("layer." + std::to_string(i) + "." + std::string(name), source,
           width);
  }
  using Op = core::plan::BoundLaunch;
  void embed() {
    if (weights.token_embedding.data)
      LaunchBatchedEmbeddingLookup(weights.token_embedding.data,
                                   weights.token_embedding.type, scratch.tokens,
                                   scratch.hidden, rows, hidden_size, stream);
    emit("embedding", scratch.hidden, hidden_size);
  }
  template<bool Ffn>
  void input_norm(const Op& op) {
    const auto& layer = weights.layers[op.layer].transformer;
    const auto& weight = Ffn ? layer.ffn_norm : layer.attn_norm;
    LaunchBatchedRMSNorm(scratch.hidden, static_cast<const float*>(weight.data),
                         scratch.normed, nullptr, rows, hidden_size, 1e-6F,
                         stream);
    stage(op.layer, Ffn ? "ffn_norm" : "attn_norm", scratch.normed,
          hidden_size);
  }
  template<bool Ffn>
  void conv_input(const Op& op) {
    const auto& block = weights.layers[op.layer];
    const auto& projection =
        Ffn ? block.ffn_conv_projection : block.attention_conv_projection;
    const auto& base = Ffn ? block.ffn_conv_base : block.attention_conv_base;
    project(projection, scratch.normed, scratch.dynamic, dynamic_size,
            hidden_size, rows);
    convolve(scratch.normed, static_cast<const float*>(base.data), 0);
    stage(op.layer, Ffn ? "ffn_conv_in" : "attn_conv_in", scratch.conv,
          hidden_size);
  }
  void qkv(const Op& op) {
    const auto& layer = weights.layers[op.layer].transformer;
    project(layer.attn_q, scratch.conv, scratch.query, query_size, hidden_size,
            rows);
    project(layer.attn_k, scratch.conv, scratch.key, kv_size, hidden_size,
            rows);
    project(layer.attn_v, scratch.conv, scratch.value, kv_size, hidden_size,
            rows);
  }
  families::decoder::AttentionOperands attention_rows(std::size_t lane) const {
    const families::decoder::AttentionOperands buffers{
        scratch.query, scratch.key, scratch.value, nullptr, scratch.attention};
    return buffers.Rows(offsets[lane], query_size, kv_size, 0);
  }
  void rope(const Op& op) {
    const auto& layer = weights.layers[op.layer].transformer;
    for (std::size_t index = 0; index < requests.size(); ++index) {
      const auto row = attention_rows(index);
      NormalizeAndRotateQK(
          row.q, row.k, static_cast<const float*>(layer.attn_q_norm.data),
          static_cast<const float*>(layer.attn_k_norm.data), config,
          config.num_attention_heads, counts[index] + 1U,
          requests[index].position, stream);
    }
    stage(op.layer, "q", scratch.query, query_size);
    stage(op.layer, "k", scratch.key, kv_size);
    stage(op.layer, "v", scratch.value, kv_size);
  }
  void attention(const Op& op) {
    for (std::size_t index = 0; index < requests.size(); ++index) {
      const auto& request = requests[index];
      const auto& executor = *request.executor;
      const auto row = attention_rows(index);
      attention::LaunchWindowAttention(
          row.q, executor.d_injected_k_[op.layer],
          executor.d_injected_v_[op.layer], row.k, row.v, row.out,
          request.position, executor.injected_context_len_, counts[index] + 1U,
          draft.sliding_window, config.num_attention_heads,
          config.num_key_value_heads, config.head_dim,
          1.0F / std::sqrt(static_cast<float>(config.head_dim)), stream,
          executor.history_capacity_, executor.history_floor_, draft.causal);
    }
    stage(op.layer, "attention", scratch.attention, query_size);
  }
  void attn_out(const Op& op) {
    const auto& block = weights.layers[op.layer];
    const auto& layer = weights.layers[op.layer].transformer;
    project(layer.attn_output, scratch.attention, scratch.projected,
            hidden_size, query_size, rows);
    stage(op.layer, "attn_output", scratch.projected, hidden_size);
    convolve(scratch.projected,
             static_cast<const float*>(block.attention_conv_base.data), 1);
    stage(op.layer, "attn_conv_out", scratch.conv, hidden_size);
  }
  void gate_up(const Op& op) {
    const auto& layer = weights.layers[op.layer].transformer;
    project(layer.ffn_gate, scratch.conv, scratch.gate, intermediate_size,
            hidden_size, rows);
    project(layer.ffn_up, scratch.conv, scratch.up, intermediate_size,
            hidden_size, rows);
    kernels::LaunchDFlashSiLUMul(scratch.gate, scratch.up,
                                 rows * intermediate_size, stream);
  }
  void ffn_down(const Op& op) {
    const auto& block = weights.layers[op.layer];
    const auto& layer = weights.layers[op.layer].transformer;
    project(layer.ffn_down, scratch.gate, scratch.down, hidden_size,
            intermediate_size, rows);
    stage(op.layer, "ffn_down", scratch.down, hidden_size);
    convolve(scratch.down, static_cast<const float*>(block.ffn_conv_base.data),
             1);
    stage(op.layer, "ffn_conv_out", scratch.conv, hidden_size);
  }
  template<bool Ffn>
  void residual(const Op& op) {
    LaunchBatchedResidualAdd(scratch.hidden, scratch.conv, scratch.hidden, rows,
                             hidden_size, stream);
    stage(op.layer, Ffn ? "output" : "attn_residual", scratch.hidden,
          hidden_size);
  }
  void norm() {
    LaunchBatchedRMSNorm(
        scratch.hidden, static_cast<const float*>(weights.output_norm.data),
        scratch.normed, nullptr, rows, hidden_size, 1e-6F, stream);
    emit("normalized", scratch.normed, hidden_size);
  }
  void head() {
    // The vocabulary projection consumes proposals only. The old hidden buffer
    // is free after normalization, and holds these compacted input rows.
    for (std::size_t index = 0; index < requests.size(); ++index) {
      HIP_CHECK(hipMemcpyAsync(
          scratch.hidden + (offsets[index] - index) * hidden_size,
          scratch.normed + (offsets[index] + 1U) * hidden_size,
          counts[index] * hidden_size * sizeof(float), hipMemcpyDeviceToDevice,
          stream));
    }
    project(weights.selector_hidden, scratch.hidden, scratch.selector,
            draft.selector_rank, hidden_size, proposal_rows);
    emit("selector_hidden", scratch.selector, draft.selector_rank, true);
    // A rotated target head reads x' = H·D·x; the selector above read the
    // unrotated rows, which are not needed again.
    if (weights.output_rotation != nullptr) {
      LaunchRotateRowsFp32(scratch.hidden, weights.output_rotation,
                           proposal_rows, hidden_size, stream);
    }
    project(weights.output, scratch.hidden, scratch.logits, config.vocab_size,
            hidden_size, proposal_rows);
    // Each request's session delta over its own proposal rows, read from the
    // unrotated normalized rows.
    for (std::size_t index = 0; index < requests.size(); ++index) {
      requests[index].executor->AddHeadDelta(
          scratch.normed + (offsets[index] + 1U) * hidden_size,
          scratch.logits + (offsets[index] - index) * config.vocab_size,
          counts[index], stream);
    }
    emit("logits", scratch.logits, config.vocab_size, true);
  }
  void select() {
    for (std::size_t index = 0; index < requests.size(); ++index)
      sequences[index] = {counts[index], requests[index].temperature,
                          requests[index].executor->PrepareDraftSampling(
                              requests[index].sampler, stream),
                          static_cast<std::uint32_t>(offsets[index] - index)};
    kernels::LaunchDFlashSelectorBatch(
        scratch.logits, scratch.selector, weights.selector_predecessor.data,
        weights.selector_successor.data, scratch.tokens, scratch.confidences,
        scratch.partial_scores, scratch.partial_ids, scratch.uniforms,
        scratch.candidates, scratch.probabilities, sequences, scratch.sequences,
        config.GenerationVocabSize(), draft.selector_rank, draft.selector_top_k,
        stream, config.vocab_size);
  }
};
void QwenDFlashGpuExecutor::BindProposalPlan() {
  using namespace core::plan;
  using F = ProposalPass;
  const KernelTable kernels{
      {"embed", FamilyKernel<&F::embed>},
      {"attn_norm", FamilyKernel<&F::input_norm<false>>},
      {"attn_conv", FamilyKernel<&F::conv_input<false>>},
      {"qkv", FamilyKernel<&F::qkv>},
      {"rope", FamilyKernel<&F::rope>},
      {"attention", FamilyKernel<&F::attention>},
      {"attn_out", FamilyKernel<&F::attn_out>},
      {"attn_residual", FamilyKernel<&F::residual<false>>},
      {"ffn_norm", FamilyKernel<&F::input_norm<true>>},
      {"ffn_conv", FamilyKernel<&F::conv_input<true>>},
      {"gate_up", FamilyKernel<&F::gate_up>},
      {"ffn_down", FamilyKernel<&F::ffn_down>},
      {"ffn_residual", FamilyKernel<&F::residual<true>>},
      {"norm", FamilyKernel<&F::norm>},
      {"head", FamilyKernel<&F::head>},
      {"select", FamilyKernel<&F::select>},
  };
  proposal_plan_ = BuildPlan(
      models::qwen::DFlashProposal(model_->GetDFlashConfig().num_layers),
      kernels);
}

std::vector<core::speculative::DraftProposal>
QwenDFlashGpuExecutor::ForwardBlockBatch(
    std::span<const QwenDFlashBlockRequest> requests) {
  for (const auto& request : requests) {
    if (request.executor)
      request.executor->CheckContinuation();
  }

  if (requests.empty() || requests.front().executor == nullptr)
    throw std::invalid_argument("DFlash2 block batch requires a coordinator");
  auto& coordinator = *requests.front().executor;
  const auto& config = coordinator.model_->GetConfig();
  const auto& draft = coordinator.model_->GetDFlashConfig();
  std::vector<std::size_t> offsets(requests.size() + 1);
  std::vector<std::uint32_t> counts(requests.size());
  for (std::size_t index = 0; index < requests.size(); ++index) {
    const auto& request = requests[index];
    const auto* executor = request.executor;
    if (executor == nullptr || executor->model_ != coordinator.model_ ||
        request.anchor >= config.GenerationVocabSize() ||
        draft.mask_token_id >= config.vocab_size ||
        request.position != executor->injected_context_len_ ||
        request.position >= executor->max_context_ ||
        !std::isfinite(request.temperature) || request.temperature < 0.0F)
      throw std::invalid_argument("DFlash2 block batch has an invalid request");
    for (std::size_t previous = 0; previous < index; ++previous) {
      if (requests[previous].executor == executor)
        throw std::invalid_argument("DFlash2 block batch repeats a session");
    }
    counts[index] = std::min({request.draft_count, draft.block_size - 1U,
                              executor->max_context_ - request.position - 1U});
    if (request.temperature > 0.0F && request.uniforms.size() < counts[index])
      throw std::invalid_argument(
          "DFlash2 block batch is missing sampling draws");
    offsets[index + 1] = offsets[index] + counts[index] + 1U;
  }
  std::vector<core::speculative::DraftProposal> proposals(requests.size());
  // An empty lane owns no output. Run its peers as independent passes.
  if (std::ranges::find(counts, 0U) != counts.end() ||
      (requests.size() > 1 && config.head_dim > 256)) {
    for (std::size_t i = 0; i < requests.size(); ++i) {
      const auto& r = requests[i];
      if (counts[i])
        proposals[i] =
            std::move(ForwardBlockBatch(requests.subspan(i, 1)).front());
      else {
        proposals[i].start_pos = r.position;
        proposals[i].candidates_per_token =
            r.temperature > 0 ? draft.selector_top_k : 0;
        if (r.confidences)
          r.confidences->clear();
      }
    }
    return proposals;
  }
  const auto rows = offsets[requests.size()];
  const auto proposal_rows = rows - requests.size();
  const auto capacity = std::bit_ceil(rows);
  const auto stream = coordinator.stream_;
  // Context injection and this block are already ordered on a shared
  // target stream. Private streams still need a dependency before use.
  for (const auto& request : requests)
    if (request.executor->stream_ != stream)
      HIP_CHECK(hipStreamSynchronize(request.executor->stream_));
  std::vector<std::uint32_t> tokens(rows, draft.mask_token_id);
  const bool sampled = std::ranges::any_of(
      requests, [](const auto& r) { return r.temperature > 0; });
  std::vector<float> uniforms(sampled ? proposal_rows : 0);
  std::vector<kernels::DFlashSelectorSequence> sequences(requests.size());
  BatchCompletion completion{stream};
  BlockWorkspace scratch{};
  if (requests.size() == 1) {
    scratch.hidden = coordinator.d_block_hidden_;
    scratch.normed = coordinator.d_block_normed_;
    scratch.conv = coordinator.d_conv_hidden_;
    scratch.dynamic = coordinator.d_dynamic_coefficients_;
    scratch.query = coordinator.d_q_;
    scratch.key = coordinator.d_k_block_;
    scratch.value = coordinator.d_v_block_;
    scratch.attention = coordinator.d_attn_out_;
    scratch.projected = coordinator.d_fused_features_;
    scratch.gate = coordinator.d_ffn_gate_;
    scratch.up = coordinator.d_ffn_up_;
    scratch.down = coordinator.d_ffn_down_;
    scratch.logits = coordinator.d_logits_;
    scratch.selector = coordinator.d_selector_hidden_;
    scratch.tokens = coordinator.d_out_token_;
    scratch.candidates = coordinator.d_selector_candidate_ids_;
    scratch.uniforms = coordinator.d_selector_uniforms_;
    scratch.probabilities = coordinator.d_selector_candidate_probabilities_;
    scratch.confidences = coordinator.d_confidences_;
    scratch.sequences = nullptr;
    scratch.partial_scores = scratch.gate;
    scratch.partial_ids = reinterpret_cast<std::uint32_t*>(scratch.up);
  } else {
    const BlockWorkspace layout(nullptr, capacity, config, draft);
    if (layout.Bytes() > coordinator.batch_scratch_bytes_) {
      auto* allocation = detail::AllocateDevice(layout.Bytes());
      if (coordinator.d_batch_scratch_ != nullptr)
        (void)hipFree(coordinator.d_batch_scratch_);
      coordinator.d_batch_scratch_ = allocation;
      coordinator.batch_scratch_bytes_ = layout.Bytes();
    }
    scratch = BlockWorkspace(static_cast<float*>(coordinator.d_batch_scratch_),
                             capacity, config, draft);
  }
  for (std::size_t index = 0; index < requests.size(); ++index) {
    const auto& request = requests[index];
    tokens[offsets[index]] = request.anchor;
    if (request.temperature > 0.0F)
      std::copy_n(request.uniforms.begin(), counts[index],
                  uniforms.begin() + offsets[index] - index);
  }
  HIP_CHECK(hipMemcpyAsync(scratch.tokens, tokens.data(),
                           rows * sizeof(std::uint32_t), hipMemcpyHostToDevice,
                           stream));
  if (!uniforms.empty())
    HIP_CHECK(hipMemcpyAsync(scratch.uniforms, uniforms.data(),
                             proposal_rows * sizeof(float),
                             hipMemcpyHostToDevice, stream));
  if (!sampled) {
    scratch.uniforms = nullptr;
    if (std::ranges::none_of(
            requests, [](const auto& r) { return r.return_candidates; })) {
      scratch.candidates = nullptr;
      scratch.probabilities = nullptr;
    }
  }
  ProposalPass pass{coordinator, requests,  offsets, counts,
                    scratch,     sequences, rows,    proposal_rows};
  core::plan::ExecutePlan(coordinator.proposal_plan_, &pass);
  for (std::size_t index = 0; index < requests.size(); ++index) {
    const auto& request = requests[index];
    auto& proposal = proposals[index];
    proposal.start_pos = request.position;
    proposal.tokens.resize(counts[index]);
    HIP_CHECK(hipMemcpyAsync(proposal.tokens.data(),
                             scratch.tokens + offsets[index] + 1U,
                             counts[index] * sizeof(tokenization::TokenId),
                             hipMemcpyDeviceToHost, stream));
    if (request.confidences) {
      request.confidences->resize(counts[index]);
      HIP_CHECK(hipMemcpyAsync(request.confidences->data(),
                               scratch.confidences + offsets[index] - index,
                               counts[index] * sizeof(float),
                               hipMemcpyDeviceToHost, stream));
    }
    if (request.temperature > 0.0F || request.return_candidates) {
      proposal.candidates_per_token = draft.selector_top_k;
      const auto count = counts[index] * draft.selector_top_k;
      const auto offset = (offsets[index] - index) * draft.selector_top_k;
      proposal.candidate_ids.resize(count);
      proposal.candidate_probabilities.resize(count);
      HIP_CHECK(hipMemcpyAsync(proposal.candidate_ids.data(),
                               scratch.candidates + offset,
                               count * sizeof(tokenization::TokenId),
                               hipMemcpyDeviceToHost, stream));
      HIP_CHECK(hipMemcpyAsync(proposal.candidate_probabilities.data(),
                               scratch.probabilities + offset,
                               count * sizeof(float), hipMemcpyDeviceToHost,
                               stream));
    }
  }
  HIP_CHECK(hipStreamSynchronize(stream));
  completion.completed = true;
  return proposals;
}

}  // namespace gufo::hip
#endif
