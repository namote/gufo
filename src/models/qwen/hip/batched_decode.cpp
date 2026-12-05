#if defined(ENGINE_ENABLE_HIP)
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <optional>
#include <stdexcept>
#include <string_view>
#include <vector>

#include "src/core/hip/hip_utils.hpp"
#include "src/models/qwen/hip/detail/attention_policy.hpp"
#include "src/models/qwen/hip/detail/decode_step.hpp"
#include "src/models/qwen/hip/executor.hpp"
#include "src/models/qwen/hip/exl3_dispatch.hpp"
#include "src/models/qwen/hip/lora.hpp"
#include "src/models/qwen/hip/ops.hpp"
#include "src/models/qwen/hip/ops/abliteration.hpp"
#include "src/models/qwen/hip/ops/hadamard.hpp"

namespace gufo::hip {
namespace {

// A batched pass writes every participant's KV rows on the coordinator's
// stream. If it throws, a participant reset returns its pool blocks after
// draining only its own stream; drain the coordinator's first so no other
// session maps a block a queued kernel still writes.
class DrainOnUnwind {
public:
  explicit DrainOnUnwind(hipStream_t stream) : stream_(stream) {}
  ~DrainOnUnwind() {
    if (std::uncaught_exceptions() > exceptions_ &&
        hipStreamSynchronize(stream_) != hipSuccess)
      (void)hipGetLastError();
  }
  DrainOnUnwind(const DrainOnUnwind&) = delete;
  DrainOnUnwind& operator=(const DrainOnUnwind&) = delete;

private:
  hipStream_t stream_;
  int exceptions_{std::uncaught_exceptions()};
};

constexpr std::size_t kMaxDecodeBatch = 8;
using R = adapt::MatrixRole;
// One LoRA launch covers every session of a batched pass.
static_assert(kMaxDecodeBatch <= kernels::rocm::adapt::kMaxSpans);
// One masked projection launch covers every session of a batched pass.
static_assert(kMaxDecodeBatch <= kQwenAbliterationMaxSpans);

// Batched RMSNorm; a rotated input group gets the rotated row instead.
void LaunchGroupNorm(const float* hidden, const float* weight, float* normed,
                     std::size_t rows, std::size_t hidden_size,
                     const std::uint32_t* signs, hipStream_t stream) {
  if (signs != nullptr) {
    LaunchBatchedRMSNormRotated(hidden, weight, normed, nullptr, rows,
                                hidden_size, 1e-6F, signs, stream);
    return;
  }
  LaunchBatchedRMSNorm(hidden, weight, normed, nullptr, rows, hidden_size,
                       1e-6F, stream);
}

// Rotates FP32 activation rows in place for a rotated input group.
void RotateGroupInput(float* rows_data, const std::uint32_t* signs,
                      std::size_t rows, std::size_t k, hipStream_t stream) {
  if (signs != nullptr) {
    LaunchRotateRowsFp32(rows_data, signs, rows, k, stream);
  }
}

[[nodiscard]] constexpr bool SupportsExactSharedProjection(
    core::GgmlType type) noexcept {
  // These formats preserve scalar FP32 arithmetic while sharing weight loads.
  return type == core::GgmlType::kQ8_0 || type == core::GgmlType::kQ8_K ||
         detail::IsNativeWmmaQuant(type);
}

void LaunchProjection(const models::QwenTensorRef& weight, const float* input,
                      float* output, std::size_t batch_size,
                      std::size_t output_size, std::size_t input_size,
                      hipStream_t stream,
                      const quant::exl3::ReferenceScratch* exl3 = nullptr) {
  if (IsExl3(weight)) {
    LaunchExl3Projection(weight, input, batch_size, output, exl3, stream);
    return;
  }
  if (SupportsExactSharedProjection(weight.type)) {
    LaunchBatchedQuantGEMMFp32(weight.type, weight.data, input, output,
                               batch_size, output_size, input_size, stream);
    return;
  }
  if (weight.type == core::GgmlType::kBF16) {
    LaunchExactBf16GEMMFp32SmallBatch(weight.data, input, output, batch_size,
                                      output_size, input_size, stream);
    return;
  }

  for (std::size_t row = 0; row < batch_size; ++row) {
    LaunchGEMV(weight.data, weight.type, input + (row * input_size),
               output + (row * output_size), output_size, input_size, stream);
  }
}

// `lora` adapts gate or up of `layer_index`: the projections take the
// unpacked route, whose gate and up rows exist in FP32 for the deltas.
void LaunchFfnActivation(const models::QwenLayerWeights& layer,
                         const QwenGpuScratchView& scratch,
                         std::size_t batch_size, std::size_t intermediate_size,
                         std::size_t hidden_size, hipStream_t stream,
                         const quant::exl3::ReferenceScratch* exl3,
                         const QwenLoraPass& lora, std::uint32_t layer_index) {
  const auto& gate = layer.ffn_gate;
  const auto& up = layer.ffn_up;
  const bool lora_in = lora.AdaptsAny({R::kFfnGate, R::kFfnUp}, layer_index);
  const bool packed_format = gate.type == core::GgmlType::kQ4_K ||
                             gate.type == core::GgmlType::kQ5_K ||
                             gate.type == core::GgmlType::kQ6_K ||
                             gate.type == core::GgmlType::kIQ4_XS ||
                             gate.type == core::GgmlType::kQ8_0;
  if (!lora_in && batch_size >= 2 && intermediate_size == 17408 &&
      hidden_size == 5120 && packed_format && gate.type == up.type &&
      gate.num_elements == intermediate_size * hidden_size &&
      up.num_elements == gate.num_elements) {
    const std::size_t matrix_bytes = gate.EncodedSizeBytes();
    const std::size_t packed_elements = 2 * batch_size * intermediate_size;
    if (gate.available_bytes >= 2 * matrix_bytes &&
        static_cast<const std::byte*>(gate.data) + matrix_bytes == up.data) {
      if (TryLaunchPackedQuantSwiGLUFp32(
              gate.type, gate.data, scratch.decode.normed.data(),
              scratch.ffn.activation.data(), batch_size, intermediate_size,
              hidden_size, stream))
        return;
      if (scratch.decode.weight_bf16.size_bytes() >=
          packed_elements * sizeof(float)) {
        // Adjacent GGUF tensors form one matrix with twice as many output rows.
        // Exact projections do not need dequantization scratch; reuse it until
        // SwiGLU has consumed the packed gate/up rows on this stream.
        auto* const packed =
            reinterpret_cast<float*>(scratch.decode.weight_bf16.data());
        LaunchProjection(gate, scratch.decode.normed.data(), packed, batch_size,
                         2 * intermediate_size, hidden_size, stream);
        LaunchPackedSwiGLUActivation(packed, scratch.ffn.activation.data(),
                                     batch_size, intermediate_size, stream);
        return;
      }
    }
  }
  LaunchProjection(gate, scratch.decode.normed.data(), scratch.ffn.gate.data(),
                   batch_size, intermediate_size, hidden_size, stream, exl3);
  LaunchProjection(up, scratch.decode.normed.data(), scratch.ffn.up.data(),
                   batch_size, intermediate_size, hidden_size, stream, exl3);
  const auto rows = static_cast<std::uint32_t>(batch_size);
  lora.After(R::kFfnGate, layer_index, scratch.decode.normed.data(),
             hidden_size, scratch.ffn.gate.data(), intermediate_size, rows);
  lora.After(R::kFfnUp, layer_index, scratch.decode.normed.data(), hidden_size,
             scratch.ffn.up.data(), intermediate_size, rows);
  LaunchBatchedSwiGLUActivation(scratch.ffn.gate.data(), scratch.ffn.up.data(),
                                scratch.ffn.activation.data(), nullptr,
                                batch_size * intermediate_size, stream);
}

// The attention input projections of `layer` for `batch_size` normed rows:
// q, k, v (full attention) or qkv, z (linear attention). EXL3 runs them as
// one group; other formats project one weight at a time.
// Then each adapted projection's LoRA delta (`lora` of `layer_index`).
void LaunchAttentionInputs(const models::QwenLayerWeights& layer,
                           const models::qwen::ModelConfig& config,
                           const QwenGpuScratchView& scratch,
                           std::size_t batch_size, hipStream_t stream,
                           const quant::exl3::ReferenceScratch* exl3,
                           const QwenLoraPass& lora,
                           std::uint32_t layer_index) {
  const float* const normed = scratch.decode.normed.data();
  const std::size_t hidden_size = config.hidden_size;
  const std::size_t kv_size =
      static_cast<std::size_t>(config.num_key_value_heads) * config.head_dim;
  if (IsExl3AttentionInput(layer)) {
    LaunchExl3AttentionInputs(
        layer, normed, batch_size,
        {scratch.ssm.qkv.data(), scratch.attention.k.data(),
         scratch.attention.v.data(), scratch.ssm.gate.data()},
        exl3, stream);
  } else if (layer.is_full_attention) {
    LaunchProjection(layer.attn_q, normed, scratch.ssm.qkv.data(), batch_size,
                     2 * config.AttentionSize(), hidden_size, stream);
    LaunchProjection(layer.attn_k, normed, scratch.attention.k.data(),
                     batch_size, kv_size, hidden_size, stream);
    LaunchProjection(layer.attn_v, normed, scratch.attention.v.data(),
                     batch_size, kv_size, hidden_size, stream);
  } else {
    LaunchProjection(layer.attn_qkv, normed, scratch.ssm.qkv.data(), batch_size,
                     config.SsmQkvSize(), hidden_size, stream);
    LaunchProjection(layer.attn_gate, normed, scratch.ssm.gate.data(),
                     batch_size, config.ssm_inner_size, hidden_size, stream);
  }
  if (!lora.active())
    return;
  const auto rows = static_cast<std::uint32_t>(batch_size);
  if (layer.is_full_attention) {
    lora.After(R::kAttnQ, layer_index, normed, hidden_size,
               scratch.ssm.qkv.data(), 2 * config.AttentionSize(), rows);
    lora.After(R::kAttnK, layer_index, normed, hidden_size,
               scratch.attention.k.data(), kv_size, rows);
    lora.After(R::kAttnV, layer_index, normed, hidden_size,
               scratch.attention.v.data(), kv_size, rows);
  } else {
    lora.After(R::kAttnQkv, layer_index, normed, hidden_size,
               scratch.ssm.qkv.data(), config.SsmQkvSize(), rows);
    lora.After(R::kAttnGate, layer_index, normed, hidden_size,
               scratch.ssm.gate.data(), config.ssm_inner_size, rows);
  }
}

// The SwiGLU FFN of `batch_size` normed rows into scratch.ffn.out.
// An adapted EXL3 FFN runs unfused (gate/up group, SwiGLU, down), so every
// row its deltas read and write exists in FP32.
void LaunchFfn(const models::QwenLayerWeights& layer,
               const models::qwen::ModelConfig& config,
               const QwenGpuScratchView& scratch, std::size_t batch_size,
               hipStream_t stream, const quant::exl3::ReferenceScratch* exl3,
               const QwenLoraPass& lora, std::uint32_t layer_index) {
  const std::size_t intermediate_size = config.intermediate_size;
  const std::size_t hidden_size = config.hidden_size;
  const auto rows = static_cast<std::uint32_t>(batch_size);
  if (IsExl3(layer.ffn_gate) &&
      lora.AdaptsAny({R::kFfnGate, R::kFfnUp, R::kFfnDown}, layer_index)) {
    const float* normed = scratch.decode.normed.data();
    const Exl3GroupOutput gate_up[] = {
        {&layer.ffn_gate, scratch.ffn.gate.data()},
        {&layer.ffn_up, scratch.ffn.up.data()}};
    LaunchExl3Projections(gate_up, normed, batch_size, exl3, stream);
    lora.After(R::kFfnGate, layer_index, normed, hidden_size,
               scratch.ffn.gate.data(), intermediate_size, rows);
    lora.After(R::kFfnUp, layer_index, normed, hidden_size,
               scratch.ffn.up.data(), intermediate_size, rows);
    LaunchBatchedSwiGLUActivation(scratch.ffn.gate.data(),
                                  scratch.ffn.up.data(),
                                  scratch.ffn.activation.data(), nullptr,
                                  batch_size * intermediate_size, stream);
    LaunchExl3Projection(layer.ffn_down, scratch.ffn.activation.data(),
                         batch_size, scratch.ffn.out.data(), exl3, stream);
    lora.After(R::kFfnDown, layer_index, scratch.ffn.activation.data(),
               intermediate_size, scratch.ffn.out.data(), hidden_size, rows);
    return;
  }
  if (IsExl3(layer.ffn_gate)) {
    LaunchExl3SwiGLUMlp(layer.ffn_gate, layer.ffn_up, layer.ffn_down,
                        scratch.decode.normed.data(), batch_size,
                        scratch.ffn.gate.data(), scratch.ffn.up.data(),
                        scratch.ffn.activation.data(), scratch.ffn.out.data(),
                        exl3, stream);
    return;
  }
  LaunchFfnActivation(layer, scratch, batch_size, intermediate_size,
                      hidden_size, stream, exl3, lora, layer_index);
  RotateGroupInput(scratch.ffn.activation.data(), layer.rotation.ffn_down_in,
                   batch_size, intermediate_size, stream);
  LaunchProjection(layer.ffn_down, scratch.ffn.activation.data(),
                   scratch.ffn.out.data(), batch_size, hidden_size,
                   intermediate_size, stream, exl3);
  lora.After(R::kFfnDown, layer_index, scratch.ffn.activation.data(),
             intermediate_size, scratch.ffn.out.data(), hidden_size, rows);
}

struct SsmControls {
  const float* alpha;
  const float* beta;
  std::size_t row_stride;
};

// Then the alpha and beta LoRA deltas (`lora` of `layer_index`).
SsmControls LaunchSsmControls(
    const models::QwenLayerWeights& layer, const QwenGpuScratchView& scratch,
    std::size_t batch_size, std::size_t time_step_rank, std::size_t hidden_size,
    hipStream_t stream, const QwenLoraPass& lora, std::uint32_t layer_index) {
  const auto rows = static_cast<std::uint32_t>(batch_size);
  const auto& alpha = layer.ssm_alpha;
  const auto& beta = layer.ssm_beta;
  if (time_step_rank == 48 && hidden_size == 5120 &&
      alpha.type == core::GgmlType::kQ8_0 && beta.type == alpha.type &&
      alpha.num_elements == time_step_rank * hidden_size &&
      beta.num_elements == alpha.num_elements) {
    const std::size_t matrix_bytes = alpha.EncodedSizeBytes();
    const std::size_t row_stride = 2 * time_step_rank;
    if (alpha.available_bytes >= 2 * matrix_bytes &&
        static_cast<const std::byte*>(alpha.data) + matrix_bytes == beta.data &&
        scratch.decode.weight_bf16.size_bytes() >=
            batch_size * row_stride * sizeof(float)) {
      // Adjacent control matrices share one launch. Recurrence already accepts
      // a row stride, so it can consume the interleaved output directly.
      auto* const packed =
          reinterpret_cast<float*>(scratch.decode.weight_bf16.data());
      LaunchProjection(alpha, scratch.decode.normed.data(), packed, batch_size,
                       row_stride, hidden_size, stream);
      lora.After(R::kSsmAlpha, layer_index, scratch.decode.normed.data(),
                 hidden_size, packed, row_stride, rows);
      lora.After(R::kSsmBeta, layer_index, scratch.decode.normed.data(),
                 hidden_size, packed + time_step_rank, row_stride, rows);
      return {packed, packed + time_step_rank, row_stride};
    }
  }
  LaunchProjection(alpha, scratch.decode.normed.data(),
                   scratch.ssm.alpha.data(), batch_size, time_step_rank,
                   hidden_size, stream);
  LaunchProjection(beta, scratch.decode.normed.data(), scratch.ssm.beta.data(),
                   batch_size, time_step_rank, hidden_size, stream);
  lora.After(R::kSsmAlpha, layer_index, scratch.decode.normed.data(),
             hidden_size, scratch.ssm.alpha.data(), time_step_rank, rows);
  lora.After(R::kSsmBeta, layer_index, scratch.decode.normed.data(),
             hidden_size, scratch.ssm.beta.data(), time_step_rank, rows);
  return {scratch.ssm.alpha.data(), scratch.ssm.beta.data(), time_step_rank};
}

// Item indices of a batch split by whether their session's LoRA adapters
// change the batched routes (QwenGpuExecutor::LoraChangesBatchRoutes); none
// when every session agrees.
struct LoraSplit {
  std::array<std::vector<std::size_t>, 2> groups;
};
template<class Item>
std::optional<LoraSplit> SplitByLoraRoutes(std::span<const Item> items) {
  LoraSplit split;
  // A null session is refused by the caller's own checks.
  for (const auto& item : items)
    if (item.executor == nullptr)
      return std::nullopt;
  for (std::size_t i = 0; i < items.size(); ++i)
    split.groups[items[i].executor->LoraChangesBatchRoutes() ? 1 : 0].push_back(
        i);
  if (split.groups[0].empty() || split.groups[1].empty())
    return std::nullopt;
  return split;
}

}  // namespace

std::vector<tokenization::TokenId> QwenGpuExecutor::ForwardTokenBatch(
    std::span<const QwenGpuBatchItem> items) {
  return ForwardTokenBatchRows(items, 2);
}

std::vector<tokenization::TokenId> QwenGpuExecutor::ForwardTokenBatchRows(
    std::span<const QwenGpuBatchItem> items, std::size_t min_rows) {
  for (const auto& item : items)
    if (item.executor)
      item.executor->CheckBatchLane(item.position);
  if (items.size() < min_rows || items.size() > kMaxDecodeBatch) {
    throw std::invalid_argument(
        "Qwen GPU decode batch requires two to eight sessions");
  }

  QwenGpuExecutor* coordinator = items.front().executor;
  if (coordinator == nullptr) {
    throw std::invalid_argument(
        "Qwen GPU decode batch contains a null session");
  }
  const auto* shared_model = coordinator->model_.get();
  const std::uint64_t shared_policy = coordinator->policy_.Fingerprint();
  for (std::size_t index = 0; index < items.size(); ++index) {
    QwenGpuExecutor* executor = items[index].executor;
    if (executor == nullptr || executor->model_.get() != shared_model ||
        executor->policy_.Fingerprint() != shared_policy) {
      throw std::invalid_argument(
          "Qwen GPU decode batch sessions are not execution-compatible");
    }
    for (std::size_t previous = 0; previous < index; ++previous) {
      if (items[previous].executor == executor) {
        throw std::invalid_argument(
            "Qwen GPU decode batch contains a duplicate session");
      }
    }
  }
  // Sessions whose LoRA adapters change the batched routes and sessions
  // without never share a pass: the fallback routes would change the others'
  // arithmetic. Every group, even of one, keeps the batched routes, so an
  // unadapted row's bits do not depend on whether such a peer is scheduled.
  if (const auto split = SplitByLoraRoutes(items); split.has_value()) {
    std::vector<tokenization::TokenId> tokens(items.size());
    for (const auto& group : split->groups) {
      if (group.empty())
        continue;
      std::vector<QwenGpuBatchItem> sub;
      for (const auto index : group)
        sub.push_back(items[index]);
      const auto result = ForwardTokenBatchRows(sub, 1);
      for (std::size_t i = 0; i < group.size(); ++i)
        tokens[group[i]] = result[i];
    }
    return tokens;
  }
  const PassScratchLease pass_scratch(*coordinator);
  const DrainOnUnwind drain(coordinator->arena_.stream);
  if (items.size() > coordinator->arena_.GetMaxBatch()) {
    throw std::length_error(
        "Qwen GPU decode width exceeds the coordinator arena capacity");
  }

  bool capture_replay = false;
  std::array<models::qwen::ContinuationWrite, kMaxDecodeBatch> writes;
  for (std::size_t i = 0; i < items.size(); ++i)
    if (auto* hooks = items[i].executor->continuation_hooks_)
      hooks->BeforeWrite(items[i].position, items[i].position + 1);
  for (std::size_t i = 0; i < items.size(); ++i)
    writes[i].Arm(items[i].executor->continuation_hooks_);
  for (const auto& item : items) {
    auto& executor = *item.executor;
    if (executor.replaying_ssm_state_) {
      executor.replaying_ssm_state_ = false;
      executor.arena_.DisableSsmReplayCapture();
    }
    // Replay and capture-flag updates may still be queued on a session's
    // stream. The coordinator takes ownership only after they finish.
    if (&executor != coordinator) {
      HIP_CHECK(hipStreamSynchronize(executor.arena_.stream));
    }
    capture_replay |= executor.arena_.IsSsmReplayCaptureActive();
    executor.arena_.MarkSsmReplayPosition(item.position);
    executor.last_hidden_offset_ = 0;
  }
  // KVarN sessions quantize their completed groups on the pass stream.
  std::array<std::uint32_t, kMaxDecodeBatch> kvarn_groups{};
  for (std::size_t i = 0; i < items.size(); ++i)
    if (auto& state = items[i].executor->arena_; state.UsesKvarn())
      kvarn_groups[i] = state
                            .PrepareKvarnPass(items[i].position, 1,
                                              coordinator->arena_.stream)
                            .read_groups;

  const std::size_t batch_size = items.size();
  const auto& weights = coordinator->weights_;
  const auto& config = weights.config;
  auto& arena = coordinator->arena_;
  const auto scratch = arena.GetScratchView(batch_size);
  const std::size_t hidden_size = config.hidden_size;
  const std::size_t vocab_size = config.vocab_size;
  const std::size_t attention_size = config.AttentionSize();
  const std::size_t kv_size =
      static_cast<std::size_t>(config.num_key_value_heads) * config.head_dim;
  const std::size_t ssm_qkv_size = config.SsmQkvSize();
  const std::size_t ssm_inner_size = config.ssm_inner_size;
  const std::size_t time_step_rank = config.ssm_time_step_rank;

  std::array<std::uint32_t, kMaxDecodeBatch> host_tokens{};
  std::array<std::uint32_t, kMaxDecodeBatch> host_positions{};
  std::array<SsmSequenceState, kMaxDecodeBatch> ssm_sequences{};
  for (std::size_t row = 0; row < batch_size; ++row) {
    host_tokens[row] = items[row].token_id;
    host_positions[row] = items[row].position;
    auto& state_arena = items[row].executor->arena_;
    auto replay = state_arena.GetSsmReplayCapture();
    replay.position = scratch.decode.prompt_tokens.data() + row;
    ssm_sequences[row] = {state_arena.BeginRecurrentWrite(), replay,
                          static_cast<std::uint32_t>(row), 1};
  }
  HIP_CHECK(hipMemcpyAsync(
      scratch.decode.prompt_tokens.data(), host_tokens.data(),
      batch_size * sizeof(std::uint32_t), hipMemcpyHostToDevice, arena.stream));
  LaunchBatchedEmbeddingLookup(weights.token_embd.data, weights.token_embd.type,
                               scratch.decode.prompt_tokens.data(),
                               scratch.decode.hidden.data(), batch_size,
                               hidden_size, arena.stream);
  for (std::size_t row = 0; row < items.size(); ++row) {
    items[row].executor->vision_input_.Inject(
        scratch.decode.hidden.data() + row * hidden_size, items[row].position,
        1, hidden_size, 1, arena.stream);
  }
  if (capture_replay) {
    // Embedding has consumed the token IDs. Reuse the buffer for the actual
    // per-session positions until every recurrent layer has captured its row.
    HIP_CHECK(hipMemcpyAsync(scratch.decode.prompt_tokens.data(),
                             host_positions.data(),
                             batch_size * sizeof(std::uint32_t),
                             hipMemcpyHostToDevice, arena.stream));
  }

  // Each session's rows take its own LoRA adapters (inactive while every
  // session is OFF).
  float* lora_plain = nullptr;
  std::array<QwenGpuExecutor*, kMaxDecodeBatch> lora_executors{};
  std::array<std::uint32_t, kMaxDecodeBatch> lora_ends{};
  for (std::size_t row = 0; row < batch_size; ++row) {
    lora_executors[row] = items[row].executor;
    lora_ends[row] = static_cast<std::uint32_t>(row + 1);
  }
  const QwenLoraPass lora = BatchLoraPass(
      std::span(lora_executors.data(), batch_size),
      std::span(lora_ends.data(), batch_size), arena.stream, &lora_plain);
  // Each session's row takes its own mode; nothing launches without a loaded
  // profile or while every session is OFF.
  const float* abliteration_directions =
      coordinator->model_->AbliterationDirections();
  const auto project = [&](float* rows, std::uint32_t layer, bool mlp) {
    if (abliteration_directions == nullptr)
      return;
    std::array<QwenAbliterationSpan, kMaxDecodeBatch> spans{};
    for (std::size_t row = 0; row < batch_size; ++row)
      spans[row] = {static_cast<std::uint32_t>(row + 1),
                    items[row].executor->AbliterationDeviceSettings()};
    LaunchQwenAbliterateRows(
        rows, abliteration_directions, std::span(spans.data(), batch_size),
        layer, mlp, config.num_layers, static_cast<std::uint32_t>(batch_size),
        static_cast<std::uint32_t>(hidden_size), arena.stream);
  };
  // The post-layer residual of sessions with nonzero residual strengths;
  // launches nothing when no session has one.
  const auto project_residual = [&](float* rows, std::uint32_t layer) {
    if (abliteration_directions == nullptr)
      return;
    std::array<QwenAbliterationSpan, kMaxDecodeBatch> spans{};
    for (std::size_t row = 0; row < batch_size; ++row)
      spans[row] = {static_cast<std::uint32_t>(row + 1),
                    items[row].executor->AbliterationResidualDeviceSettings()};
    LaunchQwenAbliterateResidualRows(
        rows, abliteration_directions, std::span(spans.data(), batch_size),
        layer, config.num_layers, static_cast<std::uint32_t>(batch_size),
        static_cast<std::uint32_t>(hidden_size), arena.stream);
  };
  EmitDecodeRouteTelemetry(weights, coordinator->policy_);
  for (std::uint32_t layer_index = 0; layer_index < config.num_layers;
       ++layer_index) {
    const auto& layer = weights.layers[layer_index];
    LaunchGroupNorm(scratch.decode.hidden.data(),
                    static_cast<const float*>(layer.attn_norm.data),
                    scratch.decode.normed.data(), batch_size, hidden_size,
                    layer.rotation.attn_in, arena.stream);

    if (layer.is_full_attention) {
      LaunchAttentionInputs(layer, config, scratch, batch_size, arena.stream,
                            arena.Exl3Scratch(), lora, layer_index);
      LaunchBatchedUnpackQG(scratch.ssm.qkv.data(), scratch.attention.q.data(),
                            scratch.ssm.gate.data(), batch_size,
                            config.num_attention_heads, config.head_dim,
                            arena.stream);

      if (!layer.attn_q_norm.empty()) {
        LaunchBatchedPerHeadRMSNorm(
            scratch.attention.q.data(),
            static_cast<const float*>(layer.attn_q_norm.data),
            scratch.attention.q.data(), batch_size, config.num_attention_heads,
            config.head_dim, 1e-6F, arena.stream);
      }
      if (!layer.attn_k_norm.empty()) {
        LaunchBatchedPerHeadRMSNorm(
            scratch.attention.k.data(),
            static_cast<const float*>(layer.attn_k_norm.data),
            scratch.attention.k.data(), batch_size, config.num_key_value_heads,
            config.head_dim, 1e-6F, arena.stream);
      }

      const std::uint32_t attention_layer =
          layer_index / config.full_attention_interval;
      for (std::size_t row = 0; row < batch_size; ++row) {
        auto& state_arena = items[row].executor->arena_;
        const std::size_t total_k = state_arena.GetAttentionKvPlaneElements();
        float* query = scratch.attention.q.data() + (row * attention_size);
        float* key = scratch.attention.k.data() + (row * kv_size);
        float* value = scratch.attention.v.data() + (row * kv_size);
        float* gate = scratch.ssm.gate.data() + (row * attention_size);
        float* context = scratch.ssm.out.data() + (row * attention_size);
        const std::uint32_t position = items[row].position;

        LaunchRoPE(query, key, config.num_attention_heads,
                   config.num_key_value_heads, config.head_dim,
                   config.rotary_dim, position, config.rope_theta, arena.stream,
                   items[row].executor->vision_input_.rope());
        if (state_arena.UsesKvarn()) {
          const auto kv = state_arena.GetKvarnView();
          LaunchKvarnWriteRows(key, value, kv, attention_layer, nullptr,
                               position, 1, arena.stream);
          LaunchKvarnDecodeAttention(query, gate, kv, context, attention_layer,
                                     nullptr, position, 1, kvarn_groups[row], 0,
                                     state_arena.GetKvarnScratch(),
                                     arena.stream);
          continue;
        }
        const bool use_split_k = detail::IsSplitKDecodeAttentionSupported(
            static_cast<std::size_t>(position) + 1, config.num_attention_heads,
            config.num_key_value_heads, config.head_dim);
        LaunchAttention(
            query, key, value, gate, state_arena.d_kv_cache,
            OffsetIfPresent(state_arena.d_kv_cache, total_k),
            state_arena.d_attention_kv_f16,
            OffsetIfPresent(
                static_cast<std::uint16_t*>(state_arena.d_attention_kv_f16),
                total_k),
            state_arena.GetKvBlockTable(), context, attention_layer, position,
            state_arena.GetMaxContext(), config.num_attention_heads,
            config.num_key_value_heads, config.head_dim, arena.stream,
            use_split_k ? arena.d_split_k_attention : nullptr);
      }
      RotateGroupInput(scratch.ssm.out.data(), layer.rotation.attn_out_in,
                       batch_size, attention_size, arena.stream);
      LaunchProjection(layer.attn_output, scratch.ssm.out.data(),
                       scratch.attention.output.data(), batch_size, hidden_size,
                       attention_size, arena.stream, arena.Exl3Scratch());
      lora.After(R::kAttnOut, layer_index, scratch.ssm.out.data(),
                 attention_size, scratch.attention.output.data(), hidden_size,
                 static_cast<std::uint32_t>(batch_size));
    } else {
      LaunchAttentionInputs(layer, config, scratch, batch_size, arena.stream,
                            arena.Exl3Scratch(), lora, layer_index);
      const auto controls =
          LaunchSsmControls(layer, scratch, batch_size, time_step_rank,
                            hidden_size, arena.stream, lora, layer_index);

      LaunchSSMConvRecurrenceBatch(
          scratch.ssm.qkv.data(),
          static_cast<const float*>(layer.ssm_conv1d.data),
          scratch.ssm.conv_out.data(), controls.alpha, controls.beta,
          static_cast<const float*>(layer.ssm_a.data),
          static_cast<const float*>(layer.ssm_dt.data),
          static_cast<const float*>(layer.ssm_norm.data),
          scratch.ssm.gate.data(), scratch.ssm.out.data(),
          std::span(ssm_sequences).first(batch_size),
          config.SsmLayerIndex(layer_index), ssm_qkv_size,
          config.ssm_group_count, config.ssm_time_step_rank,
          config.ssm_state_size, config.SsmValueSize(), controls.row_stride,
          ssm_inner_size, arena.stream, arena.GetRecurrentStateStorage());

      RotateGroupInput(scratch.ssm.out.data(), layer.rotation.ssm_out_in,
                       batch_size, ssm_inner_size, arena.stream);

      LaunchProjection(layer.ssm_out, scratch.ssm.out.data(),
                       scratch.attention.output.data(), batch_size, hidden_size,
                       ssm_inner_size, arena.stream, arena.Exl3Scratch());
      lora.After(R::kSsmOut, layer_index, scratch.ssm.out.data(),
                 ssm_inner_size, scratch.attention.output.data(), hidden_size,
                 static_cast<std::uint32_t>(batch_size));
    }

    project(scratch.attention.output.data(), layer_index, false);
    LaunchBatchedResidualAdd(
        scratch.decode.hidden.data(), scratch.attention.output.data(),
        scratch.decode.hidden.data(), batch_size, hidden_size, arena.stream);
    LaunchGroupNorm(scratch.decode.hidden.data(),
                    static_cast<const float*>(layer.ffn_norm.data),
                    scratch.decode.normed.data(), batch_size, hidden_size,
                    layer.rotation.ffn_in, arena.stream);

    LaunchFfn(layer, config, scratch, batch_size, arena.stream,
              arena.Exl3Scratch(), lora, layer_index);
    project(scratch.ffn.out.data(), layer_index, true);
    LaunchBatchedResidualAdd(
        scratch.decode.hidden.data(), scratch.ffn.out.data(),
        scratch.decode.hidden.data(), batch_size, hidden_size, arena.stream);
    project_residual(scratch.decode.hidden.data(), layer_index);

    for (std::size_t row = 0; row < batch_size; ++row) {
      auto& state_arena = items[row].executor->arena_;
      if (const auto tap = state_arena.GetTargetLayerCaptureIndex(layer_index);
          tap.has_value()) {
        HIP_CHECK(hipMemcpyAsync(
            state_arena.d_target_layer_features + (*tap * hidden_size),
            scratch.decode.hidden.data() + (row * hidden_size),
            hidden_size * sizeof(float), hipMemcpyDeviceToDevice,
            arena.stream));
      }
    }
  }

  LaunchGroupNorm(scratch.decode.hidden.data(),
                  static_cast<const float*>(weights.output_norm.data),
                  scratch.decode.normed.data(), batch_size, hidden_size,
                  weights.head_in_rotation, arena.stream);
  coordinator->EnsureVerificationLogits(batch_size);
  LaunchProjection(weights.output, scratch.decode.normed.data(),
                   coordinator->d_verification_logits_, batch_size, vocab_size,
                   hidden_size, arena.stream, arena.Exl3Scratch());
  QwenHeadLora(lora, weights, scratch.decode.hidden.data(),
               scratch.decode.normed.data(), lora_plain,
               coordinator->d_verification_logits_, vocab_size,
               static_cast<std::uint32_t>(batch_size));
  LaunchBatchedGPUArgmax(coordinator->d_verification_logits_,
                         scratch.decode.prompt_tokens.data(), batch_size,
                         config.GenerationVocabSize(), scratch.ffn.out,
                         arena.stream, vocab_size);

  std::array<std::uint32_t, kMaxDecodeBatch> host_frontiers{};
  HIP_CHECK(hipMemcpyAsync(
      host_frontiers.data(), scratch.decode.prompt_tokens.data(),
      batch_size * sizeof(std::uint32_t), hipMemcpyDeviceToHost, arena.stream));
  for (std::size_t row = 0; row < batch_size; ++row) {
    auto& state_arena = items[row].executor->arena_;
    if (&state_arena != &arena || row != 0) {
      HIP_CHECK(hipMemcpyAsync(
          state_arena.d_hidden,
          scratch.decode.hidden.data() + (row * hidden_size),
          hidden_size * sizeof(float), hipMemcpyDeviceToDevice, arena.stream));
    }
    HIP_CHECK(hipMemcpyAsync(
        state_arena.d_logits,
        coordinator->d_verification_logits_ + (row * vocab_size),
        vocab_size * sizeof(float), hipMemcpyDeviceToDevice, arena.stream));
  }
  HIP_CHECK(hipStreamSynchronize(arena.stream));

  for (std::size_t row = 0; row < batch_size; ++row)
    (void)CheckedSampleToken(host_frontiers[row], config.GenerationVocabSize());
  for (std::size_t i = 0; i < items.size(); ++i)
    writes[i].Commit(items[i].position + 1, true);
  return {host_frontiers.begin(),
          host_frontiers.begin() + static_cast<std::ptrdiff_t>(batch_size)};
}

std::vector<tokenization::TokenId>
QwenGpuExecutor::ForwardDecodeEquivalentVerificationChunk(
    std::span<const tokenization::TokenId> candidate_tokens,
    std::uint32_t start_pos, bool capture_logits) {
  if (candidate_tokens.empty()) {
    h_verification_hidden_.clear();
    h_verification_logits_.clear();
    last_verification_rows_ = 0;
    return {};
  }
  const QwenGpuVerificationItem item{this, candidate_tokens, start_pos,
                                     capture_logits};
  auto predictions = ForwardVerificationBatch(std::span(&item, 1));
  return std::move(predictions.front());
}

std::vector<std::vector<tokenization::TokenId>>
QwenGpuExecutor::ForwardVerificationBatch(
    std::span<const QwenGpuVerificationItem> items) {
  for (const auto& item : items)
    if (item.executor)
      item.executor->CheckReset();
  if (items.empty() || items.size() > kMaxDecodeBatch ||
      items.front().executor == nullptr) {
    throw std::invalid_argument(
        "Qwen verification requires one to eight sessions");
  }
  // As ForwardTokenBatch: LoRA fallback routes never mix with other sessions.
  if (const auto split = SplitByLoraRoutes(items); split.has_value()) {
    std::vector<std::vector<tokenization::TokenId>> predictions(items.size());
    for (const auto& group : split->groups) {
      if (group.empty())
        continue;
      std::vector<QwenGpuVerificationItem> sub;
      for (const auto index : group)
        sub.push_back(items[index]);
      auto result = ForwardVerificationBatch(sub);
      for (std::size_t i = 0; i < group.size(); ++i)
        predictions[group[i]] = std::move(result[i]);
    }
    return predictions;
  }
  auto& coordinator = *items.front().executor;
  const PassScratchLease pass_scratch(coordinator);
  const DrainOnUnwind drain(coordinator.arena_.stream);
  auto& arena_ = coordinator.arena_;
  const auto& weights_ = coordinator.weights_;
  const auto& config = weights_.config;
  const bool capture_prompt_hidden_ = coordinator.capture_prompt_hidden_;
  const auto policy = coordinator.policy_.Fingerprint();
  constexpr std::size_t kMaxRows = kMaxDecodeBatch * kMaxDecodeBatch;
  std::array<std::size_t, kMaxDecodeBatch> offsets{};
  std::size_t batch_size = 0;
  for (std::size_t index = 0; index < items.size(); ++index) {
    const auto& item = items[index];
    const auto* executor = item.executor;
    if (executor == nullptr || executor->model_ != coordinator.model_ ||
        executor->policy_.Fingerprint() != policy ||
        executor->capture_prompt_hidden_ != capture_prompt_hidden_ ||
        !std::ranges::equal(executor->arena_.GetTargetLayerCapture(),
                            arena_.GetTargetLayerCapture()) ||
        item.tokens.empty() || item.tokens.size() > kMaxDecodeBatch) {
      throw std::invalid_argument(
          "Qwen verification has incompatible sessions or token counts");
    }
    for (std::size_t previous = 0; previous < index; ++previous) {
      if (items[previous].executor == executor)
        throw std::invalid_argument("Qwen verification repeats a session");
    }
    if (item.position > executor->arena_.GetMaxContext() ||
        item.tokens.size() > executor->arena_.GetMaxContext() - item.position) {
      throw std::length_error("Qwen verification exceeds a session context");
    }
    offsets[index] = batch_size;
    batch_size += item.tokens.size();
  }
  if (batch_size > arena_.GetMaxBatch()) {
    throw std::length_error(
        "Qwen verification exceeds coordinator scratch capacity");
  }
  std::array<models::qwen::ContinuationWrite, kMaxDecodeBatch> writes;
  for (std::size_t i = 0; i < items.size(); ++i)
    if (auto* hooks = items[i].executor->continuation_hooks_)
      hooks->BeforeWrite(items[i].position,
                         items[i].position + static_cast<std::uint32_t>(
                                                 items[i].tokens.size()));
  for (std::size_t i = 0; i < items.size(); ++i)
    writes[i].Arm(items[i].executor->continuation_hooks_);
  for (const auto& item : items) {
    auto& executor = *item.executor;
    if (&executor != &coordinator)
      HIP_CHECK(hipStreamSynchronize(executor.arena_.stream));
    executor.replaying_ssm_state_ = false;
    executor.last_verification_rows_ = item.tokens.size();
    executor.h_verification_hidden_.clear();
    executor.h_verification_logits_.clear();
  }
  // KVarN sessions quantize their completed groups on the pass stream.
  std::array<KvarnPassPlan, kMaxDecodeBatch> kvarn_plans{};
  for (std::size_t i = 0; i < items.size(); ++i)
    if (auto& state = items[i].executor->arena_; state.UsesKvarn())
      kvarn_plans[i] = state.PrepareKvarnPass(
          items[i].position, static_cast<std::uint32_t>(items[i].tokens.size()),
          arena_.stream);
  const auto scratch = arena_.GetScratchView(batch_size);
  const std::size_t hidden_size = config.hidden_size;
  const std::size_t vocab_size = config.vocab_size;
  const std::size_t attention_size = config.AttentionSize();
  const std::size_t kv_size =
      static_cast<std::size_t>(config.num_key_value_heads) * config.head_dim;
  const std::size_t ssm_qkv_size = config.SsmQkvSize();
  const std::size_t ssm_inner_size = config.ssm_inner_size;
  const std::size_t time_step_rank = config.ssm_time_step_rank;
  const std::size_t captured_layer_count =
      arena_.GetTargetLayerCapture().size();
  const std::size_t feature_width = captured_layer_count * hidden_size;
  const std::size_t feature_elements =
      capture_prompt_hidden_ ? batch_size * feature_width : 0;
  const std::size_t feature_rows =
      feature_elements / vocab_size + (feature_elements % vocab_size != 0);
  // The last FFN releases this scratch before the vocabulary projection.
  // Reuse it for the combined rows; each session retains only its own logits.
  const auto full_gate = arena_.GetScratchView(arena_.GetMaxBatch()).ffn.gate;
  const bool reuse_gate =
      items.size() > 1 && full_gate.size() >= batch_size * vocab_size;
  coordinator.EnsureVerificationLogits(std::max(
      reuse_gate ? items.front().tokens.size() : batch_size, feature_rows));
  auto* const feature_buffer = coordinator.d_verification_logits_;
  auto* const logits_buffer =
      reuse_gate ? full_gate.data() : coordinator.d_verification_logits_;
  for (const auto& item : items) {
    if (item.executor != &coordinator)
      item.executor->EnsureVerificationLogits(item.tokens.size());
    if (capture_prompt_hidden_)
      item.executor->h_verification_hidden_.resize(
          item.tokens.size() * (feature_width ? feature_width : hidden_size));
  }
  std::array<std::uint32_t, kMaxRows> host_tokens{};
  std::array<std::uint32_t, kMaxRows> host_positions{};
  std::array<SsmSequenceState, kMaxDecodeBatch> ssm_sequences{};
  for (std::size_t index = 0; index < items.size(); ++index) {
    const auto& item = items[index];
    auto& state_arena = item.executor->arena_;
    auto replay = state_arena.GetSsmReplayCapture();
    replay.position = scratch.decode.prompt_tokens.data() + offsets[index];
    ssm_sequences[index] = {state_arena.BeginRecurrentWrite(), replay,
                            static_cast<std::uint32_t>(offsets[index]),
                            static_cast<std::uint32_t>(item.tokens.size())};
    for (std::size_t row = 0; row < item.tokens.size(); ++row) {
      const auto position = item.position + static_cast<std::uint32_t>(row);
      host_tokens[offsets[index] + row] = item.tokens[row];
      host_positions[offsets[index] + row] = position;
      item.executor->arena_.MarkSsmReplayPosition(position);
    }
  }
  HIP_CHECK(hipMemcpyAsync(scratch.decode.prompt_tokens.data(),
                           host_tokens.data(),
                           batch_size * sizeof(std::uint32_t),
                           hipMemcpyHostToDevice, arena_.stream));
  LaunchBatchedEmbeddingLookup(
      weights_.token_embd.data, weights_.token_embd.type,
      scratch.decode.prompt_tokens.data(), scratch.decode.hidden.data(),
      batch_size, hidden_size, arena_.stream);
  for (std::size_t index = 0; index < items.size(); ++index) {
    items[index].executor->vision_input_.Inject(
        scratch.decode.hidden.data() + offsets[index] * hidden_size,
        items[index].position, items[index].tokens.size(), hidden_size, 1,
        arena_.stream);
  }
  HIP_CHECK(hipMemcpyAsync(scratch.decode.prompt_tokens.data(),
                           host_positions.data(),
                           batch_size * sizeof(std::uint32_t),
                           hipMemcpyHostToDevice, arena_.stream));
  // Each session's rows take its own LoRA adapters (inactive while every
  // session is OFF).
  float* lora_plain = nullptr;
  std::array<QwenGpuExecutor*, kMaxDecodeBatch> lora_executors{};
  std::array<std::uint32_t, kMaxDecodeBatch> lora_ends{};
  for (std::size_t index = 0; index < items.size(); ++index) {
    lora_executors[index] = items[index].executor;
    lora_ends[index] =
        static_cast<std::uint32_t>(offsets[index] + items[index].tokens.size());
  }
  const QwenLoraPass lora = BatchLoraPass(
      std::span(lora_executors.data(), items.size()),
      std::span(lora_ends.data(), items.size()), arena_.stream, &lora_plain);
  // Each session's rows take its own mode, so target verification uses the
  // intervention (drafts stay unmodified); nothing launches without a loaded
  // profile or while every session is OFF.
  const float* abliteration_directions =
      coordinator.model_->AbliterationDirections();
  const auto project = [&](float* rows, std::uint32_t layer, bool mlp) {
    if (abliteration_directions == nullptr)
      return;
    std::array<QwenAbliterationSpan, kMaxDecodeBatch> spans{};
    for (std::size_t index = 0; index < items.size(); ++index)
      spans[index] = {static_cast<std::uint32_t>(offsets[index] +
                                                 items[index].tokens.size()),
                      items[index].executor->AbliterationDeviceSettings()};
    LaunchQwenAbliterateRows(
        rows, abliteration_directions, std::span(spans.data(), items.size()),
        layer, mlp, config.num_layers, static_cast<std::uint32_t>(batch_size),
        static_cast<std::uint32_t>(hidden_size), arena_.stream);
  };
  // The post-layer residual of sessions with nonzero residual strengths;
  // launches nothing when no session has one.
  const auto project_residual = [&](float* rows, std::uint32_t layer) {
    if (abliteration_directions == nullptr)
      return;
    std::array<QwenAbliterationSpan, kMaxDecodeBatch> spans{};
    for (std::size_t index = 0; index < items.size(); ++index)
      spans[index] = {
          static_cast<std::uint32_t>(offsets[index] +
                                     items[index].tokens.size()),
          items[index].executor->AbliterationResidualDeviceSettings()};
    LaunchQwenAbliterateResidualRows(
        rows, abliteration_directions, std::span(spans.data(), items.size()),
        layer, config.num_layers, static_cast<std::uint32_t>(batch_size),
        static_cast<std::uint32_t>(hidden_size), arena_.stream);
  };
  EmitDecodeRouteTelemetry(weights_, coordinator.policy_);
  for (std::uint32_t layer_index = 0; layer_index < config.num_layers;
       ++layer_index) {
    const auto& layer = weights_.layers[layer_index];
    const auto route_plan =
        ResolveQwenLayerRoute(coordinator.policy_, QwenExecutionMode::kDecode,
                              layer.is_full_attention);

    LaunchGroupNorm(scratch.decode.hidden.data(),
                    static_cast<const float*>(layer.attn_norm.data),
                    scratch.decode.normed.data(), batch_size, hidden_size,
                    layer.rotation.attn_in, arena_.stream);

    if (layer.is_full_attention) {
      LaunchAttentionInputs(layer, config, scratch, batch_size, arena_.stream,
                            arena_.Exl3Scratch(), lora, layer_index);
      LaunchBatchedUnpackQG(scratch.ssm.qkv.data(), scratch.attention.q.data(),
                            scratch.ssm.gate.data(), batch_size,
                            config.num_attention_heads, config.head_dim,
                            arena_.stream);

      const std::uint32_t attention_layer =
          layer_index / config.full_attention_interval;
      const bool fused_qknorm_rope_kv =
          route_plan.fuse_qk_norm_rope_kv &&
          detail::IsFusedQkNormSupported(config.head_dim);
      if (!fused_qknorm_rope_kv) {
        if (!layer.attn_q_norm.empty()) {
          LaunchBatchedPerHeadRMSNorm(
              scratch.attention.q.data(),
              static_cast<const float*>(layer.attn_q_norm.data),
              scratch.attention.q.data(), batch_size,
              config.num_attention_heads, config.head_dim, 1e-6F,
              arena_.stream);
        }
        if (!layer.attn_k_norm.empty()) {
          LaunchBatchedPerHeadRMSNorm(
              scratch.attention.k.data(),
              static_cast<const float*>(layer.attn_k_norm.data),
              scratch.attention.k.data(), batch_size,
              config.num_key_value_heads, config.head_dim, 1e-6F,
              arena_.stream);
        }
      }

      for (std::size_t index = 0; index < items.size(); ++index) {
        const auto& item = items[index];
        auto& state_arena = item.executor->arena_;
        const std::size_t offset = offsets[index];
        const std::size_t sequence_size = item.tokens.size();
        const std::uint32_t start_pos = item.position;
        const std::size_t total_k = state_arena.GetAttentionKvPlaneElements();
        if (fused_qknorm_rope_kv) {
          LaunchBatchedFusedQKNormRoPEKvWrite(
              (scratch.attention.q.data() + offset * attention_size),
              (scratch.attention.k.data() + offset * kv_size),
              (scratch.attention.v.data() + offset * kv_size),
              static_cast<const float*>(layer.attn_q_norm.data),
              static_cast<const float*>(layer.attn_k_norm.data),
              (scratch.attention.q.data() + offset * attention_size),
              (scratch.attention.k.data() + offset * kv_size),
              state_arena.d_kv_cache,
              OffsetIfPresent(state_arena.d_kv_cache, total_k),
              state_arena.d_attention_kv_f16,
              OffsetIfPresent(
                  static_cast<std::uint16_t*>(state_arena.d_attention_kv_f16),
                  total_k),
              state_arena.GetKvBlockTable(), attention_layer, start_pos,
              sequence_size, state_arena.GetMaxContext(),
              config.num_attention_heads, config.num_key_value_heads,
              config.head_dim, config.rotary_dim, config.rope_theta, 1e-6F,
              arena_.stream, item.executor->vision_input_.rope());
          if (state_arena.UsesKvarn()) {
            LaunchKvarnPassAttention(
                scratch.attention.q.data() + offset * attention_size,
                scratch.attention.k.data() + offset * kv_size,
                scratch.attention.v.data() + offset * kv_size,
                scratch.ssm.gate.data() + offset * attention_size,
                state_arena.GetKvarnView(),
                scratch.ssm.out.data() + offset * attention_size,
                attention_layer, start_pos,
                static_cast<std::uint32_t>(sequence_size), kvarn_plans[index],
                state_arena.GetKvarnScratch(), arena_.stream);
            continue;
          }
          // Exact verification projections do not use weight dequantization
          // scratch. Reuse it for independent split-K rows without allocating
          // another buffer or changing the scalar decode workspace.
          auto attention_scratch = scratch.attention.split_k;
          if (scratch.decode.weight_bf16.size_bytes() >=
              sequence_size * attention_scratch.size_bytes()) {
            attention_scratch = {
                reinterpret_cast<float*>(scratch.decode.weight_bf16.data()),
                sequence_size * attention_scratch.size()};
          }
          LaunchCausalDecodeAttention(
              (scratch.attention.q.data() + offset * attention_size),
              (scratch.ssm.gate.data() + offset * attention_size),
              state_arena.d_kv_cache,
              OffsetIfPresent(state_arena.d_kv_cache, total_k),
              state_arena.d_attention_kv_f16,
              OffsetIfPresent(
                  static_cast<std::uint16_t*>(state_arena.d_attention_kv_f16),
                  total_k),
              state_arena.GetKvBlockTable(),
              (scratch.ssm.out.data() + offset * attention_size),
              attention_layer, start_pos, sequence_size,
              state_arena.GetMaxContext(), config.num_attention_heads,
              config.num_key_value_heads, config.head_dim, arena_.stream,
              attention_scratch);
        } else {
          for (std::size_t row = 0; row < sequence_size; ++row) {
            float* const query =
                (scratch.attention.q.data() + offset * attention_size) +
                (row * attention_size);
            float* const key = (scratch.attention.k.data() + offset * kv_size) +
                               (row * kv_size);
            const std::uint32_t position = host_positions[offset + row];
            LaunchRoPE(query, key, config.num_attention_heads,
                       config.num_key_value_heads, config.head_dim,
                       config.rotary_dim, position, config.rope_theta,
                       arena_.stream, item.executor->vision_input_.rope());
            if (state_arena.UsesKvarn())
              continue;
            LaunchAttention(
                query, key,
                (scratch.attention.v.data() + offset * kv_size) + row * kv_size,
                (scratch.ssm.gate.data() + offset * attention_size) +
                    row * attention_size,
                state_arena.d_kv_cache,
                OffsetIfPresent(state_arena.d_kv_cache, total_k),
                state_arena.d_attention_kv_f16,
                OffsetIfPresent(
                    static_cast<std::uint16_t*>(state_arena.d_attention_kv_f16),
                    total_k),
                state_arena.GetKvBlockTable(),
                (scratch.ssm.out.data() + offset * attention_size) +
                    row * attention_size,
                attention_layer, position, state_arena.GetMaxContext(),
                config.num_attention_heads, config.num_key_value_heads,
                config.head_dim, arena_.stream,
                state_arena.d_split_k_attention);
          }
          if (state_arena.UsesKvarn()) {
            // Every row's K and V before the causal attention of all rows.
            LaunchKvarnPassAttention(
                scratch.attention.q.data() + offset * attention_size,
                scratch.attention.k.data() + offset * kv_size,
                scratch.attention.v.data() + offset * kv_size,
                scratch.ssm.gate.data() + offset * attention_size,
                state_arena.GetKvarnView(),
                scratch.ssm.out.data() + offset * attention_size,
                attention_layer, start_pos,
                static_cast<std::uint32_t>(sequence_size), kvarn_plans[index],
                state_arena.GetKvarnScratch(), arena_.stream);
          }
        }
      }
      RotateGroupInput(scratch.ssm.out.data(), layer.rotation.attn_out_in,
                       batch_size, attention_size, arena_.stream);
      LaunchProjection(layer.attn_output, scratch.ssm.out.data(),
                       scratch.attention.output.data(), batch_size, hidden_size,
                       attention_size, arena_.stream, arena_.Exl3Scratch());
      lora.After(R::kAttnOut, layer_index, scratch.ssm.out.data(),
                 attention_size, scratch.attention.output.data(), hidden_size,
                 static_cast<std::uint32_t>(batch_size));
    } else {
      LaunchAttentionInputs(layer, config, scratch, batch_size, arena_.stream,
                            arena_.Exl3Scratch(), lora, layer_index);
      const auto controls =
          LaunchSsmControls(layer, scratch, batch_size, time_step_rank,
                            hidden_size, arena_.stream, lora, layer_index);
      LaunchSSMConvRecurrenceBatch(
          scratch.ssm.qkv.data(),
          static_cast<const float*>(layer.ssm_conv1d.data),
          scratch.ssm.conv_out.data(), controls.alpha, controls.beta,
          static_cast<const float*>(layer.ssm_a.data),
          static_cast<const float*>(layer.ssm_dt.data),
          static_cast<const float*>(layer.ssm_norm.data),
          scratch.ssm.gate.data(), scratch.ssm.out.data(),
          std::span(ssm_sequences).first(items.size()),
          config.SsmLayerIndex(layer_index), ssm_qkv_size,
          config.ssm_group_count, config.ssm_time_step_rank,
          config.ssm_state_size, config.SsmValueSize(), controls.row_stride,
          ssm_inner_size, arena_.stream, arena_.GetRecurrentStateStorage());

      RotateGroupInput(scratch.ssm.out.data(), layer.rotation.ssm_out_in,
                       batch_size, ssm_inner_size, arena_.stream);

      LaunchProjection(layer.ssm_out, scratch.ssm.out.data(),
                       scratch.attention.output.data(), batch_size, hidden_size,
                       ssm_inner_size, arena_.stream, arena_.Exl3Scratch());
      lora.After(R::kSsmOut, layer_index, scratch.ssm.out.data(),
                 ssm_inner_size, scratch.attention.output.data(), hidden_size,
                 static_cast<std::uint32_t>(batch_size));
    }

    project(scratch.attention.output.data(), layer_index, false);
    LaunchBatchedResidualAdd(
        scratch.decode.hidden.data(), scratch.attention.output.data(),
        scratch.decode.hidden.data(), batch_size, hidden_size, arena_.stream);
    LaunchGroupNorm(scratch.decode.hidden.data(),
                    static_cast<const float*>(layer.ffn_norm.data),
                    scratch.decode.normed.data(), batch_size, hidden_size,
                    layer.rotation.ffn_in, arena_.stream);

    LaunchFfn(layer, config, scratch, batch_size, arena_.stream,
              arena_.Exl3Scratch(), lora, layer_index);
    project(scratch.ffn.out.data(), layer_index, true);
    LaunchBatchedResidualAdd(
        scratch.decode.hidden.data(), scratch.ffn.out.data(),
        scratch.decode.hidden.data(), batch_size, hidden_size, arena_.stream);
    project_residual(scratch.decode.hidden.data(), layer_index);
    if (capture_prompt_hidden_) {
      if (const auto tap = arena_.GetTargetLayerCaptureIndex(layer_index);
          tap.has_value()) {
        float* const destination = feature_buffer + (*tap * hidden_size);
        HIP_CHECK(hipMemcpy2DAsync(destination, feature_width * sizeof(float),
                                   scratch.decode.hidden.data(),
                                   hidden_size * sizeof(float),
                                   hidden_size * sizeof(float), batch_size,
                                   hipMemcpyDeviceToDevice, arena_.stream));
      }
    }
  }

  for (std::size_t index = 0; index < items.size(); ++index) {
    const auto& item = items[index];
    auto& executor = *item.executor;
    const std::size_t offset = offsets[index];
    if (capture_prompt_hidden_ && captured_layer_count > 0) {
      HIP_CHECK(
          hipMemcpyAsync(executor.h_verification_hidden_.data(),
                         feature_buffer + offset * feature_width,
                         item.tokens.size() * feature_width * sizeof(float),
                         hipMemcpyDeviceToHost, arena_.stream));
      HIP_CHECK(hipMemcpyAsync(
          executor.arena_.d_target_layer_features,
          feature_buffer + (offset + item.tokens.size() - 1) * feature_width,
          feature_width * sizeof(float), hipMemcpyDeviceToDevice,
          arena_.stream));
    } else if (capture_prompt_hidden_) {
      HIP_CHECK(
          hipMemcpyAsync(executor.h_verification_hidden_.data(),
                         scratch.decode.hidden.data() + offset * hidden_size,
                         item.tokens.size() * hidden_size * sizeof(float),
                         hipMemcpyDeviceToHost, arena_.stream));
    }
    if (&executor == &coordinator) {
      executor.last_hidden_offset_ = (item.tokens.size() - 1) * hidden_size;
    } else {
      HIP_CHECK(hipMemcpyAsync(
          executor.arena_.d_hidden,
          scratch.decode.hidden.data() +
              (offset + item.tokens.size() - 1) * hidden_size,
          hidden_size * sizeof(float), hipMemcpyDeviceToDevice, arena_.stream));
      executor.last_hidden_offset_ = 0;
    }
  }
  LaunchGroupNorm(scratch.decode.hidden.data(),
                  static_cast<const float*>(weights_.output_norm.data),
                  scratch.decode.normed.data(), batch_size, hidden_size,
                  weights_.head_in_rotation, arena_.stream);
  LaunchProjection(weights_.output, scratch.decode.normed.data(), logits_buffer,
                   batch_size, vocab_size, hidden_size, arena_.stream,
                   arena_.Exl3Scratch());
  QwenHeadLora(lora, weights_, scratch.decode.hidden.data(),
               scratch.decode.normed.data(), lora_plain, logits_buffer,
               vocab_size, static_cast<std::uint32_t>(batch_size));
  auto* const d_out_tokens = scratch.decode.prompt_tokens.data();
  LaunchBatchedGPUArgmax(logits_buffer, d_out_tokens, batch_size,
                         config.GenerationVocabSize(), scratch.ffn.out,
                         arena_.stream, vocab_size);
  std::array<tokenization::TokenId, kMaxRows> host_predictions{};
  HIP_CHECK(hipMemcpyAsync(host_predictions.data(), d_out_tokens,
                           batch_size * sizeof(tokenization::TokenId),
                           hipMemcpyDeviceToHost, arena_.stream));
  for (std::size_t index = 0; index < items.size(); ++index) {
    const auto& item = items[index];
    auto& executor = *item.executor;
    const std::size_t count = item.tokens.size() * vocab_size;
    const auto* logits = logits_buffer + offsets[index] * vocab_size;
    if (logits != executor.d_verification_logits_) {
      HIP_CHECK(hipMemcpyAsync(executor.d_verification_logits_, logits,
                               count * sizeof(float), hipMemcpyDeviceToDevice,
                               arena_.stream));
    }
    if (item.capture_logits) {
      executor.h_verification_logits_.resize(count);
      HIP_CHECK(hipMemcpyAsync(executor.h_verification_logits_.data(), logits,
                               count * sizeof(float), hipMemcpyDeviceToHost,
                               arena_.stream));
    }
  }
  HIP_CHECK(hipStreamSynchronize(arena_.stream));
  for (std::size_t row = 0; row < batch_size; ++row)
    (void)CheckedSampleToken(host_predictions[row],
                             config.GenerationVocabSize());
  std::vector<std::vector<tokenization::TokenId>> predictions;
  predictions.reserve(items.size());
  for (std::size_t index = 0; index < items.size(); ++index) {
    const auto& item = items[index];
    predictions.emplace_back(
        host_predictions.begin() + offsets[index],
        host_predictions.begin() + offsets[index] + item.tokens.size());
  }
  for (std::size_t i = 0; i < items.size(); ++i)
    writes[i].Commit(
        items[i].position + static_cast<std::uint32_t>(items[i].tokens.size()),
        false);
  return predictions;
}

}  // namespace gufo::hip
#endif  // defined(ENGINE_ENABLE_HIP)
