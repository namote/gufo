#if defined(ENGINE_ENABLE_HIP)
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include "src/core/hip/hip_utils.hpp"
#include "src/core/hip/snapshot_transfer.hpp"
#include "src/core/speculative/snapshot_io.hpp"
#include "src/models/qwen/dflash_weights.hpp"
#include "src/models/qwen/hip/dflash.hpp"
#include "src/models/qwen/hip/exl3_dispatch.hpp"
#include "src/models/qwen/hip/kernels/dflash_kernels.hpp"
#include "src/models/qwen/hip/mtp/detail/allocation.hpp"
#include "src/models/qwen/hip/ops.hpp"

namespace gufo::hip {
namespace {
using namespace gufo::core::speculative::snapshot;

constexpr std::array<std::uint8_t, 8> kDFlashGpuPersistentMagic = {
    'G', 'D', 'F', 'G', 'P', 'U', '0', '1'};
constexpr std::uint32_t kDFlashGpuPersistentVersion = 2;
constexpr std::size_t kDFlashGpuPersistentHeaderBytes = 64;

template<typename T>
void AllocateBuffer(T*& pointer, std::size_t elements) {
  pointer = static_cast<T*>(detail::AllocateDevice(elements * sizeof(T)));
}

// Allocate and estimate one projection tile for both single and packed heads.
void VisitHeadBuffers(const QwenDFlashGpuModel& model,
                      quant::exl3::ReferenceScratch& scratch, auto buffer) {
  const std::size_t hidden = model.GetConfig().hidden_size;
  scratch.rotated_elements = kExl3FastMaxRows * hidden;
  scratch.weight_elements = 64U << 20U;
  scratch.fast_input_elements = kExl3FastRotatedRows * hidden;
  scratch.fast_counter_count =
      (std::size_t{model.GetConfig().vocab_size} + 127) / 128;
  buffer(scratch.rotated, scratch.rotated_elements);
  buffer(scratch.weight, scratch.weight_elements);
  buffer(scratch.fast_input, scratch.fast_input_elements);
  buffer(scratch.fast_counters, scratch.fast_counter_count);
}

/// Upper width of the packed small-batch GEMM route.
constexpr std::size_t kDFlashMaxSharedBatch = 8;

}  // namespace

void QwenDFlashGpuExecutor::TraceTensor(const DFlashTrace& trace,
                                        std::string_view name,
                                        const float* device, std::size_t count,
                                        hipStream_t stream) {
  if (!trace)
    return;
  std::vector<float> host(count);
  HIP_CHECK(hipMemcpyAsync(host.data(), device, count * sizeof(float),
                           hipMemcpyDeviceToHost, stream));
  HIP_CHECK(hipStreamSynchronize(stream));
  trace(name, host);
}

QwenDFlashGpuSnapshot::~QwenDFlashGpuSnapshot() {
  if (d_k_ != nullptr) {
    (void)hipFree(d_k_);
  }
  if (d_v_ != nullptr) {
    (void)hipFree(d_v_);
  }
}

std::size_t QwenDFlashGpuSnapshot::PersistentPayloadBytes() const {
  return CheckedPersistentAdd(kDFlashGpuPersistentHeaderBytes, payload_bytes_);
}

std::size_t QwenDFlashGpuSnapshot::SerializePersistent(
    std::span<std::uint8_t> destination) const {
  const std::size_t expected_bytes = PersistentPayloadBytes();
  if (destination.size() != expected_bytes) {
    throw std::invalid_argument(
        "DFlash GPU persistent destination size is invalid");
  }
  if (history_capacity_ == 0 || history_capacity_ > max_context_ ||
      valid_context_ > max_context_ ||
      (kv_width_ != 0 &&
       valid_context_ > std::numeric_limits<std::size_t>::max() / kv_width_) ||
      elements_per_layer_ != static_cast<std::size_t>(
                                 std::min(valid_context_, history_capacity_)) *
                                 kv_width_ ||
      (elements_per_layer_ != 0 &&
       num_layers_ >
           std::numeric_limits<std::size_t>::max() / elements_per_layer_)) {
    throw std::invalid_argument("DFlash GPU snapshot metadata is malformed");
  }
  const std::size_t total_elements =
      static_cast<std::size_t>(num_layers_) * elements_per_layer_;
  if (total_elements >
      std::numeric_limits<std::size_t>::max() / sizeof(float)) {
    throw std::overflow_error("DFlash GPU persistent size overflows");
  }
  const std::size_t bytes_per_kind = total_elements * sizeof(float);
  if (bytes_per_kind >
          std::numeric_limits<std::size_t>::max() - bytes_per_kind ||
      payload_bytes_ != bytes_per_kind + bytes_per_kind ||
      (bytes_per_kind != 0 && (d_k_ == nullptr || d_v_ == nullptr))) {
    throw std::invalid_argument("DFlash GPU snapshot payload is malformed");
  }

  // K/V copies overwrite the payload; do not clear those pages on the CPU.
  std::fill_n(destination.begin(), kDFlashGpuPersistentHeaderBytes,
              std::uint8_t{0});
  std::copy(kDFlashGpuPersistentMagic.begin(), kDFlashGpuPersistentMagic.end(),
            destination.begin());
  PutLittleEndian<std::uint32_t>(destination, 8, kDFlashGpuPersistentVersion);
  PutLittleEndian<std::uint32_t>(
      destination, 12,
      static_cast<std::uint32_t>(kDFlashGpuPersistentHeaderBytes));
  PutLittleEndian<std::uint32_t>(destination, 16, num_layers_);
  PutLittleEndian<std::uint32_t>(destination, 20, kv_width_);
  PutLittleEndian<std::uint32_t>(destination, 24, max_context_);
  PutLittleEndian<std::uint32_t>(destination, 28, valid_context_);
  PutLittleEndian<std::uint64_t>(
      destination, 32, static_cast<std::uint64_t>(elements_per_layer_));
  PutLittleEndian<std::uint64_t>(destination, 40,
                                 static_cast<std::uint64_t>(payload_bytes_));
  PutLittleEndian<std::uint64_t>(destination, 48,
                                 static_cast<std::uint64_t>(expected_bytes));

  PutLittleEndian<std::uint64_t>(destination, 56, history_capacity_);

  if (bytes_per_kind != 0) {
    SnapshotTransfer transfer;
    transfer.Copy(destination.data() + kDFlashGpuPersistentHeaderBytes, d_k_,
                  bytes_per_kind);
    transfer.Copy(
        destination.data() + kDFlashGpuPersistentHeaderBytes + bytes_per_kind,
        d_v_, bytes_per_kind);
  }
  return destination.size();
}

void QwenDFlashGpuExecutor::NormalizeAndRotateQK(
    float* query, float* key, const float* query_weight,
    const float* key_weight, const models::qwen::ModelConfig& config,
    std::uint32_t query_heads, std::size_t rows, std::uint32_t position,
    hipStream_t stream) {
  // The target's fused kernel has the same reduction and RoPE arithmetic.
  // DFlash2 keeps its own ring cache, so only the in-place Q/K outputs are
  // used.
  if (config.head_dim <= 256) {
    LaunchBatchedFusedQKNormRoPEKvWrite(
        query, key, key, query_weight, key_weight, query, key, nullptr, nullptr,
        nullptr, nullptr, KvBlockTable{}, 0, position, rows, 0, query_heads,
        config.num_key_value_heads, config.head_dim, config.rotary_dim,
        config.rope_theta, 1e-6F, stream);
    return;
  }
  if (query_heads != 0) {
    LaunchBatchedPerHeadRMSNorm(query, query_weight, query, rows, query_heads,
                                config.head_dim, 1e-6F, stream);
  }
  LaunchBatchedPerHeadRMSNorm(key, key_weight, key, rows,
                              config.num_key_value_heads, config.head_dim,
                              1e-6F, stream);
  LaunchBatchedRoPE(query, key, rows, query_heads, config.num_key_value_heads,
                    config.head_dim, config.rotary_dim, position,
                    config.rope_theta, stream);
}

QwenDFlashGpuExecutor::QwenDFlashGpuExecutor(
    std::shared_ptr<const QwenDFlashGpuModel> model, std::uint32_t max_context,
    hipStream_t stream)
    : model_(std::move(model)),
      max_context_(max_context),
      stream_(stream),
      owns_stream_(stream == nullptr) {
  try {
    BindProposalPlan();
    Allocate();
    Reset();
  } catch (...) {
    Free();
    throw;
  }
}

QwenDFlashGpuExecutor::~QwenDFlashGpuExecutor() {
  if (stream_ != nullptr) {
    (void)hipStreamSynchronize(stream_);
  }
  Free();
}

std::unique_ptr<QwenDFlashGpuExecutor> QwenDFlashGpuExecutor::Create(
    std::shared_ptr<const QwenDFlashGpuModel> model, std::uint32_t max_context,
    std::string* error_msg, hipStream_t stream) {
  if (model == nullptr || max_context == 0 ||
      max_context > model->GetConfig().context_length) {
    if (error_msg != nullptr) {
      *error_msg = "DFlash GPU executor context is invalid";
    }
    return nullptr;
  }
  try {
    return std::unique_ptr<QwenDFlashGpuExecutor>(
        new QwenDFlashGpuExecutor(std::move(model), max_context, stream));
  } catch (const std::exception& exception) {
    if (error_msg != nullptr) {
      *error_msg = exception.what();
    }
    return nullptr;
  }
}

void QwenDFlashGpuExecutor::Allocate() {
  const auto& cfg = model_->GetConfig();
  const auto& df_cfg = model_->GetDFlashConfig();
  const std::size_t hidden_size = cfg.hidden_size;
  const std::size_t intermediate_size = cfg.intermediate_size;
  const std::size_t kv_dim =
      static_cast<std::size_t>(cfg.num_key_value_heads) * cfg.head_dim;
  const std::size_t q_dim = cfg.AttentionSize();
  const std::size_t block_size = df_cfg.block_size;
  const std::size_t num_layers = df_cfg.num_layers;
  const std::size_t enc_in_dim = df_cfg.target_layer_ids.size() * hidden_size;
  const std::size_t dynamic_size =
      2U * df_cfg.conv_kernel_size * (hidden_size / df_cfg.conv_group_size);

  if (owns_stream_ && hipStreamCreate(&stream_) != hipSuccess) {
    stream_ = nullptr;
    throw std::runtime_error("DFlash hipStreamCreate failed");
  }
  if (block_size > kDFlashMaxSharedBatch) {
    HIPBLAS_CHECK(hipblasCreate(&hipblas_handle_));
    HIPBLAS_CHECK(hipblasSetStream(hipblas_handle_, stream_));
    hipblaslt_gemm_ = std::make_unique<HipblasLtGemm>();
  }

  // Attention only reads the sliding window. Preserve FP32 values and global
  // RoPE positions, but reuse physical slots as history advances.
  history_capacity_ = std::min(max_context_, df_cfg.sliding_window);
  injection_capacity_ = std::min(max_context_, std::uint32_t{256});
  // Allocate KV caches per layer
  d_injected_k_.resize(num_layers, nullptr);
  d_injected_v_.resize(num_layers, nullptr);
  for (std::size_t i = 0; i < num_layers; ++i) {
    AllocateBuffer(d_injected_k_[i], history_capacity_ * kv_dim);
    AllocateBuffer(d_injected_v_[i], history_capacity_ * kv_dim);
  }

  const auto allocate_scratch = [this](auto*& pointer, std::size_t elements) {
    AllocateBuffer(pointer, elements);
    scratch_bytes_ += elements * sizeof(*pointer);
  };
  // Scratch buffers for prompt injection & block drafting
  allocate_scratch(d_target_features_, injection_capacity_ * enc_in_dim);
  allocate_scratch(
      d_fused_features_,
      std::max<std::size_t>(injection_capacity_, block_size) * hidden_size);
  allocate_scratch(
      d_block_normed_,
      std::max<std::size_t>(injection_capacity_, block_size) * hidden_size);
  allocate_scratch(
      d_k_block_,
      std::max<std::size_t>(injection_capacity_, block_size) * kv_dim);
  allocate_scratch(
      d_v_block_,
      std::max<std::size_t>(injection_capacity_, block_size) * kv_dim);

  // Scratch buffers for block drafting (size = block_size)
  allocate_scratch(d_block_hidden_, block_size * hidden_size);
  allocate_scratch(d_conv_hidden_, block_size * hidden_size);
  allocate_scratch(d_dynamic_coefficients_, block_size * dynamic_size);
  allocate_scratch(d_q_, block_size * q_dim);
  allocate_scratch(d_attn_out_, block_size * q_dim);
  const auto selector_scratch_elements =
      kernels::DFlashSelectorScratchElements(cfg.vocab_size);
  const auto ffn_scratch_width =
      std::max(intermediate_size, selector_scratch_elements);
  allocate_scratch(d_ffn_gate_, block_size * ffn_scratch_width);
  allocate_scratch(d_ffn_up_, block_size * ffn_scratch_width);
  allocate_scratch(d_ffn_down_, block_size * hidden_size);
  allocate_scratch(d_logits_, block_size * cfg.vocab_size);
  allocate_scratch(d_selector_hidden_, block_size * df_cfg.selector_rank);
  allocate_scratch(d_selector_candidate_ids_,
                   block_size * df_cfg.selector_top_k);
  allocate_scratch(d_selector_candidate_probabilities_,
                   block_size * df_cfg.selector_top_k);
  allocate_scratch(d_selector_uniforms_, block_size);
  allocate_scratch(d_confidences_, block_size);
  allocate_scratch(d_out_token_, block_size);
  if (block_size > kDFlashMaxSharedBatch)
    allocate_scratch(d_bf16_input_, block_size * intermediate_size);
  if (IsExl3(model_->GetWeights().output)) {
    VisitHeadBuffers(*model_, exl3_scratch_,
                     [&](auto*& pointer, std::size_t elements) {
                       const auto bytes = elements * sizeof(*pointer);
                       HIP_CHECK(hipMalloc(&pointer, bytes));
                       scratch_bytes_ += bytes;
                     });
    HIP_CHECK(
        hipMemset(exl3_scratch_.fast_counters, 0,
                  exl3_scratch_.fast_counter_count * sizeof(std::uint32_t)));
  }

  PrewarmBlockGemms();
}

void QwenDFlashGpuExecutor::PrewarmBlockGemms() {
  if (hipblaslt_gemm_ == nullptr) {
    return;
  }

  const auto& weights = model_->GetWeights();
  const auto& cfg = model_->GetConfig();
  const auto& df_cfg = model_->GetDFlashConfig();
  if (weights.layers.empty() || df_cfg.block_size < 2) {
    return;
  }

  const auto& layer = weights.layers.front();
  const std::size_t hidden_size = cfg.hidden_size;
  const std::size_t intermediate_size = cfg.intermediate_size;
  const std::size_t q_dim = cfg.AttentionSize();
  const std::size_t kv_dim =
      static_cast<std::size_t>(cfg.num_key_value_heads) * cfg.head_dim;
  const std::size_t dynamic_size =
      2U * df_cfg.conv_kernel_size * (hidden_size / df_cfg.conv_group_size);

  HIP_CHECK(hipMemsetAsync(d_block_normed_, 0,
                           df_cfg.block_size * hidden_size * sizeof(float),
                           stream_));
  HIP_CHECK(hipMemsetAsync(d_conv_hidden_, 0,
                           df_cfg.block_size * hidden_size * sizeof(float),
                           stream_));
  HIP_CHECK(hipMemsetAsync(d_attn_out_, 0,
                           df_cfg.block_size * q_dim * sizeof(float), stream_));
  HIP_CHECK(hipMemsetAsync(
      d_ffn_gate_, 0, df_cfg.block_size * intermediate_size * sizeof(float),
      stream_));

  const auto prewarm = [&](const models::QwenTensorRef& weight,
                           const float* input, float* output,
                           std::size_t batch_size, std::size_t output_size,
                           std::size_t input_size) {
    if (weight.type == core::GgmlType::kBF16 &&
        batch_size > kDFlashMaxSharedBatch) {
      RunBlockGemm(weight, input, output, batch_size, output_size, input_size);
    }
  };

  for (std::size_t block_count = 2; block_count <= df_cfg.block_size;
       ++block_count) {
    prewarm(layer.attention_conv_projection, d_block_normed_,
            d_dynamic_coefficients_, block_count, dynamic_size, hidden_size);
    prewarm(layer.transformer.attn_q, d_conv_hidden_, d_q_, block_count, q_dim,
            hidden_size);
    prewarm(layer.transformer.attn_k, d_conv_hidden_, d_k_block_, block_count,
            kv_dim, hidden_size);
    prewarm(layer.transformer.attn_output, d_attn_out_, d_fused_features_,
            block_count, hidden_size, q_dim);
    prewarm(layer.transformer.ffn_gate, d_conv_hidden_, d_ffn_gate_,
            block_count, intermediate_size, hidden_size);
    prewarm(layer.transformer.ffn_down, d_ffn_gate_, d_ffn_down_, block_count,
            hidden_size, intermediate_size);
  }

  for (std::size_t draft_count = 1; draft_count < df_cfg.block_size;
       ++draft_count) {
    prewarm(weights.selector_hidden, d_block_normed_, d_selector_hidden_,
            draft_count, df_cfg.selector_rank, hidden_size);
    prewarm(weights.output, d_block_normed_, d_logits_, draft_count,
            cfg.vocab_size, hidden_size);
  }

  HIP_CHECK(hipStreamSynchronize(stream_));
}

void QwenDFlashGpuExecutor::AddHeadDelta(const float* x, float* logits,
                                         std::size_t rows,
                                         hipStream_t stream) const {
  if (rows == 0 || !HeadDeltaActive())
    return;
  head_delta_(x, logits, static_cast<std::uint32_t>(rows), stream);
}

void QwenDFlashGpuExecutor::RunBlockGemm(const models::QwenTensorRef& weight,
                                         const float* input, float* output,
                                         std::size_t batch_size,
                                         std::size_t output_size,
                                         std::size_t input_size, bool packed) {
  if (IsExl3(weight)) {
    LaunchExl3Projection(weight, input, batch_size, output, &exl3_scratch_,
                         stream_);
    return;
  }
  // opt-q4kxl: the Q4_K_M DFlash-2 companion keeps its K-quant weights packed
  // (PackBlockMatrix), so they must take a quant-aware route. The dense
  // LaunchBatchedGEMM below reads its operand as F32 or BF16 and would walk far
  // past the end of a 0.56 byte-per-element Q4_K row.
  if (weight.type == core::GgmlType::kQ8_0 ||
      detail::IsNativeWmmaQuant(weight.type)) {
    // The FP32-activation route streams each quantized weight row once for the
    // whole block and needs no BF16 activation round trip. It also beat the
    // matrix-core W8A8 route once the shared kernel read activations as float4
    // (11.3 vs 12.2 ms per draft block), so there is one route here.
    if (packed || batch_size <= kDFlashMaxSharedBatch) {
      LaunchBatchedQuantGEMMFp32(weight.type, weight.data, input, output,
                                 batch_size, output_size, input_size, stream_);
      return;
    }
    LaunchFloatToBfloat16(input, d_bf16_input_, batch_size * input_size,
                          stream_);
    LaunchBatchedQuantGEMMBf16(weight.type, weight.data, d_bf16_input_, output,
                               batch_size, output_size, input_size, stream_);
    return;
  }

  if (weight.type != core::GgmlType::kBF16) {
    LaunchBatchedGEMM(weight.data, false, input, output, batch_size,
                      output_size, input_size, stream_);
    return;
  }

  if (packed || batch_size <= kDFlashMaxSharedBatch) {
    LaunchExactBf16GEMMFp32SmallBatch(weight.data, input, output, batch_size,
                                      output_size, input_size, stream_);
    return;
  }

  LaunchFloatToBfloat16(input, d_bf16_input_, batch_size * input_size, stream_);
  if (hipblaslt_gemm_ != nullptr &&
      hipblaslt_gemm_->RunBf16(weight.data, d_bf16_input_, output, batch_size,
                               output_size, input_size, stream_)) {
    return;
  }
  LaunchHipblasGEMMBF16(hipblas_handle_, weight.data, d_bf16_input_, output,
                        batch_size, output_size, input_size, stream_);
}

void QwenDFlashGpuExecutor::RunInjectGemm(const models::QwenTensorRef& weight,
                                          const float* input, float* output,
                                          std::size_t num_tokens,
                                          std::size_t output_size,
                                          std::size_t input_size) {
  if (weight.data == nullptr || num_tokens == 0) {
    return;
  }
  // Share weight reads across tokens without rounding the FP32 features.
  // Sixteen rows amortize the large BF16 feature projection best; quantized
  // projections and tails use the existing kernels for up to eight rows.
  const bool is_bf16 = weight.type == core::GgmlType::kBF16;
  const bool is_packed_quant = weight.type == core::GgmlType::kQ8_0 ||
                               detail::IsNativeWmmaQuant(weight.type);
  if (!is_bf16 && !is_packed_quant) {
    LaunchBatchedGEMM(weight.data, is_bf16, input, output, num_tokens,
                      output_size, input_size, stream_);
    return;
  }

  for (std::size_t offset = 0; offset < num_tokens;) {
    const std::size_t chunk =
        is_bf16 && num_tokens - offset >= 16
            ? 16
            : std::min(kDFlashMaxSharedBatch, num_tokens - offset);
    const float* chunk_input = input + (offset * input_size);
    float* chunk_output = output + (offset * output_size);
    if (is_bf16) {
      LaunchExactBf16GEMMFp32SmallBatch(weight.data, chunk_input, chunk_output,
                                        chunk, output_size, input_size,
                                        stream_);
    } else {
      LaunchBatchedQuantGEMMFp32(weight.type, weight.data, chunk_input,
                                 chunk_output, chunk, output_size, input_size,
                                 stream_);
    }
    offset += chunk;
  }
}

void QwenDFlashGpuExecutor::Free() noexcept {
  for (float** ptr : {&exl3_scratch_.rotated, &exl3_scratch_.weight}) {
    if (*ptr != nullptr) {
      (void)hipFree(*ptr);
      *ptr = nullptr;
    }
  }
  if (exl3_scratch_.fast_input != nullptr) {
    (void)hipFree(exl3_scratch_.fast_input);
    exl3_scratch_.fast_input = nullptr;
  }
  if (exl3_scratch_.fast_counters != nullptr) {
    (void)hipFree(exl3_scratch_.fast_counters);
    exl3_scratch_.fast_counters = nullptr;
  }
  for (auto*& ptr : d_injected_k_) {
    if (ptr != nullptr) {
      (void)hipFree(ptr);
      ptr = nullptr;
    }
  }
  for (auto*& ptr : d_injected_v_) {
    if (ptr != nullptr) {
      (void)hipFree(ptr);
      ptr = nullptr;
    }
  }
  if (d_target_features_ != nullptr)
    (void)hipFree(d_target_features_);
  if (d_fused_features_ != nullptr)
    (void)hipFree(d_fused_features_);
  if (d_block_hidden_ != nullptr)
    (void)hipFree(d_block_hidden_);
  if (d_block_normed_ != nullptr)
    (void)hipFree(d_block_normed_);
  if (d_conv_hidden_ != nullptr)
    (void)hipFree(d_conv_hidden_);
  if (d_dynamic_coefficients_ != nullptr) {
    (void)hipFree(d_dynamic_coefficients_);
  }
  if (d_q_ != nullptr)
    (void)hipFree(d_q_);
  if (d_k_block_ != nullptr)
    (void)hipFree(d_k_block_);
  if (d_v_block_ != nullptr)
    (void)hipFree(d_v_block_);
  if (d_attn_out_ != nullptr)
    (void)hipFree(d_attn_out_);
  if (d_ffn_gate_ != nullptr)
    (void)hipFree(d_ffn_gate_);
  if (d_ffn_up_ != nullptr)
    (void)hipFree(d_ffn_up_);
  if (d_ffn_down_ != nullptr)
    (void)hipFree(d_ffn_down_);
  if (d_logits_ != nullptr)
    (void)hipFree(d_logits_);
  if (d_selector_hidden_ != nullptr)
    (void)hipFree(d_selector_hidden_);
  if (d_selector_candidate_ids_ != nullptr) {
    (void)hipFree(d_selector_candidate_ids_);
  }
  if (d_selector_candidate_probabilities_ != nullptr) {
    (void)hipFree(d_selector_candidate_probabilities_);
  }
  if (d_selector_uniforms_ != nullptr) {
    (void)hipFree(d_selector_uniforms_);
  }
  if (d_confidences_ != nullptr)
    (void)hipFree(d_confidences_);
  if (d_out_token_ != nullptr)
    (void)hipFree(d_out_token_);
  if (d_bf16_input_ != nullptr)
    (void)hipFree(d_bf16_input_);
  if (d_batch_scratch_ != nullptr)
    (void)hipFree(d_batch_scratch_);
  hipblaslt_gemm_.reset();
  if (hipblas_handle_ != nullptr) {
    (void)hipblasDestroy(hipblas_handle_);
    hipblas_handle_ = nullptr;
  }
  if (owns_stream_ && stream_ != nullptr) {
    (void)hipStreamDestroy(stream_);
    stream_ = nullptr;
  }
}

std::size_t QwenDFlashGpuExecutor::StateBytes() const noexcept {
  const std::size_t kv_width =
      static_cast<std::size_t>(model_->GetConfig().num_key_value_heads) *
      model_->GetConfig().head_dim;
  return 2U * model_->GetDFlashConfig().num_layers * history_capacity_ *
         kv_width * sizeof(float);
}

QwenGpuMemoryUsage QwenDFlashGpuExecutor::GetMemoryUsage() const noexcept {
  return {StateBytes(), scratch_bytes_ + batch_scratch_bytes_};
}

QwenGpuMemoryUsage QwenDFlashGpuExecutor::EstimateMemoryUsage(
    const QwenDFlashGpuModel& model, std::uint32_t max_context,
    std::size_t max_batch_width, std::uint32_t draft_tokens) {
  if (max_context == 0 || max_context > model.GetConfig().context_length ||
      max_batch_width == 0)
    throw std::invalid_argument("DFlash memory estimate has invalid limits");
  const auto& config = model.GetConfig();
  const auto& draft = model.GetDFlashConfig();
  const std::size_t hidden = config.hidden_size;
  const std::size_t kv =
      static_cast<std::size_t>(config.num_key_value_heads) * config.head_dim;
  const std::size_t block = draft.block_size;
  const std::size_t injection = std::min(max_context, std::uint32_t{256});
  const std::size_t shared = std::max(injection, block);
  const std::size_t dynamic =
      2U * draft.conv_kernel_size * (hidden / draft.conv_group_size);
  const auto ffn_scratch_width = std::max<std::size_t>(
      config.intermediate_size,
      kernels::DFlashSelectorScratchElements(config.vocab_size));
  const std::size_t scratch_elements =
      injection * draft.target_layer_ids.size() * hidden +
      shared * (2U * hidden + 2U * kv) +
      block * (3U * hidden + dynamic + 2U * config.AttentionSize() +
               2U * ffn_scratch_width + config.vocab_size +
               draft.selector_rank + 2U * draft.selector_top_k + 3U);
  QwenGpuMemoryUsage usage{
      .request_state_bytes = 2U * draft.num_layers *
                             static_cast<std::size_t>(
                                 std::min(max_context, draft.sliding_window)) *
                             kv * sizeof(float),
      .temporary_scratch_bytes = scratch_elements * sizeof(float),
  };
  if (IsExl3(model.GetWeights().output)) {
    quant::exl3::ReferenceScratch head{};
    VisitHeadBuffers(model, head, [&](auto* pointer, std::size_t elements) {
      usage.temporary_scratch_bytes += elements * sizeof(*pointer);
    });
  }
  if (block > kDFlashMaxSharedBatch)
    usage.temporary_scratch_bytes +=
        block * config.intermediate_size * sizeof(hip_bfloat16);
  if (max_batch_width > 1 && config.head_dim <= 256)
    usage.temporary_scratch_bytes += BatchScratchBytes(
        model, max_batch_width *
                   std::min<std::size_t>(
                       {block, max_context, std::size_t{draft_tokens} + 1}));
  return usage;
}

std::size_t QwenDFlashGpuExecutor::SnapshotPayloadBytes() const noexcept {
  const std::size_t kv_width =
      static_cast<std::size_t>(model_->GetConfig().num_key_value_heads) *
      model_->GetConfig().head_dim;
  return 2U * model_->GetDFlashConfig().num_layers *
         std::min(injected_context_len_, history_capacity_) * kv_width *
         sizeof(float);
}

std::unique_ptr<QwenDFlashGpuSnapshot> QwenDFlashGpuExecutor::SaveSnapshot()
    const {
  const std::size_t kv_width =
      static_cast<std::size_t>(model_->GetConfig().num_key_value_heads) *
      model_->GetConfig().head_dim;
  const std::size_t elements_per_layer =
      static_cast<std::size_t>(
          std::min(injected_context_len_, history_capacity_)) *
      kv_width;
  const std::size_t total_elements =
      model_->GetDFlashConfig().num_layers * elements_per_layer;
  const std::size_t bytes = total_elements * sizeof(float);

  auto snapshot =
      std::unique_ptr<QwenDFlashGpuSnapshot>(new QwenDFlashGpuSnapshot());
  snapshot->elements_per_layer_ = elements_per_layer;
  snapshot->num_layers_ = model_->GetDFlashConfig().num_layers;
  snapshot->kv_width_ = static_cast<std::uint32_t>(kv_width);
  snapshot->max_context_ = max_context_;
  snapshot->valid_context_ = injected_context_len_;
  snapshot->history_capacity_ = history_capacity_;
  snapshot->payload_bytes_ = SnapshotPayloadBytes();

  if (bytes == 0) {
    return snapshot;
  }
  HIP_CHECK(hipMalloc(&snapshot->d_k_, bytes));
  HIP_CHECK(hipMalloc(&snapshot->d_v_, bytes));
  auto* snapshot_k = static_cast<float*>(snapshot->d_k_);
  auto* snapshot_v = static_cast<float*>(snapshot->d_v_);
  for (std::size_t layer = 0; layer < snapshot->num_layers_; ++layer) {
    HIP_CHECK(hipMemcpyAsync(
        snapshot_k + layer * elements_per_layer, d_injected_k_[layer],
        elements_per_layer * sizeof(float), hipMemcpyDeviceToDevice, stream_));
    HIP_CHECK(hipMemcpyAsync(
        snapshot_v + layer * elements_per_layer, d_injected_v_[layer],
        elements_per_layer * sizeof(float), hipMemcpyDeviceToDevice, stream_));
  }
  HIP_CHECK(hipStreamSynchronize(stream_));
  return snapshot;
}

void QwenDFlashGpuExecutor::RestoreSnapshot(
    const QwenDFlashGpuSnapshot& snapshot) {
  CheckContinuation();
  const std::size_t kv_width =
      static_cast<std::size_t>(model_->GetConfig().num_key_value_heads) *
      model_->GetConfig().head_dim;
  const std::size_t expected_elements_per_layer =
      static_cast<std::size_t>(
          std::min(snapshot.valid_context_, history_capacity_)) *
      kv_width;
  if (snapshot.num_layers_ != model_->GetDFlashConfig().num_layers ||
      snapshot.kv_width_ != kv_width || snapshot.max_context_ != max_context_ ||
      snapshot.valid_context_ > max_context_ ||
      snapshot.history_capacity_ != history_capacity_ ||
      snapshot.elements_per_layer_ != expected_elements_per_layer) {
    throw std::invalid_argument(
        "DFlash snapshot is incompatible with the executor");
  }
  const std::size_t bytes =
      snapshot.elements_per_layer_ * snapshot.num_layers_ * sizeof(float);
  if (bytes != 0 && (snapshot.d_k_ == nullptr || snapshot.d_v_ == nullptr)) {
    throw std::invalid_argument("DFlash snapshot payload is incomplete");
  }
  const auto* snapshot_k = static_cast<const float*>(snapshot.d_k_);
  const auto* snapshot_v = static_cast<const float*>(snapshot.d_v_);
  for (std::size_t layer = 0; layer < snapshot.num_layers_; ++layer) {
    if (snapshot.elements_per_layer_ == 0) {
      continue;
    }
    HIP_CHECK(hipMemcpyAsync(d_injected_k_[layer],
                             snapshot_k + layer * snapshot.elements_per_layer_,
                             snapshot.elements_per_layer_ * sizeof(float),
                             hipMemcpyDeviceToDevice, stream_));
    HIP_CHECK(hipMemcpyAsync(d_injected_v_[layer],
                             snapshot_v + layer * snapshot.elements_per_layer_,
                             snapshot.elements_per_layer_ * sizeof(float),
                             hipMemcpyDeviceToDevice, stream_));
  }
  HIP_CHECK(hipStreamSynchronize(stream_));
  injected_context_len_ = snapshot.valid_context_;
  history_floor_ = 0;
}

void QwenDFlashGpuExecutor::RestorePersistentSnapshot(
    std::span<const std::uint8_t> payload) {
  CheckContinuation();
  if (payload.size() < kDFlashGpuPersistentHeaderBytes ||
      !std::equal(kDFlashGpuPersistentMagic.begin(),
                  kDFlashGpuPersistentMagic.end(), payload.begin()) ||
      GetLittleEndian<std::uint32_t>(payload, 8) !=
          kDFlashGpuPersistentVersion ||
      GetLittleEndian<std::uint32_t>(payload, 12) !=
          kDFlashGpuPersistentHeaderBytes ||
      GetLittleEndian<std::uint64_t>(payload, 56) != history_capacity_) {
    throw std::invalid_argument("DFlash GPU persistent header is invalid");
  }
  const std::uint32_t num_layers = GetLittleEndian<std::uint32_t>(payload, 16);
  const std::uint32_t kv_width = GetLittleEndian<std::uint32_t>(payload, 20);
  const std::uint32_t max_context = GetLittleEndian<std::uint32_t>(payload, 24);
  const std::uint32_t valid_context =
      GetLittleEndian<std::uint32_t>(payload, 28);
  const std::size_t elements_per_layer =
      PersistentSizeFromU64(GetLittleEndian<std::uint64_t>(payload, 32));
  const std::size_t payload_bytes =
      PersistentSizeFromU64(GetLittleEndian<std::uint64_t>(payload, 40));
  const std::size_t total_bytes =
      PersistentSizeFromU64(GetLittleEndian<std::uint64_t>(payload, 48));

  const std::size_t expected_kv_width =
      static_cast<std::size_t>(model_->GetConfig().num_key_value_heads) *
      model_->GetConfig().head_dim;
  if (expected_kv_width > std::numeric_limits<std::uint32_t>::max() ||
      num_layers != model_->GetDFlashConfig().num_layers ||
      kv_width != expected_kv_width || max_context != max_context_ ||
      valid_context > max_context_ ||
      (kv_width != 0 &&
       valid_context > std::numeric_limits<std::size_t>::max() / kv_width) ||
      elements_per_layer !=
          static_cast<std::size_t>(std::min(valid_context, history_capacity_)) *
              kv_width ||
      (elements_per_layer != 0 &&
       num_layers >
           std::numeric_limits<std::size_t>::max() / elements_per_layer)) {
    throw std::invalid_argument(
        "DFlash GPU persistent metadata is incompatible");
  }
  const std::size_t total_elements =
      static_cast<std::size_t>(num_layers) * elements_per_layer;
  if (total_elements >
      std::numeric_limits<std::size_t>::max() / sizeof(float)) {
    throw std::overflow_error("DFlash GPU persistent size overflows");
  }
  const std::size_t bytes_per_kind = total_elements * sizeof(float);
  if (bytes_per_kind >
          std::numeric_limits<std::size_t>::max() - bytes_per_kind ||
      payload_bytes != bytes_per_kind + bytes_per_kind ||
      total_bytes != payload.size() ||
      CheckedPersistentAdd(kDFlashGpuPersistentHeaderBytes, payload_bytes) !=
          payload.size()) {
    throw std::invalid_argument(
        "DFlash GPU persistent payload size is invalid");
  }

  for (std::size_t layer = 0; layer < num_layers; ++layer) {
    if (elements_per_layer == 0) {
      continue;
    }
    const std::size_t layer_bytes = elements_per_layer * sizeof(float);
    const std::size_t layer_offset = layer * layer_bytes;
    HIP_CHECK(hipMemcpyAsync(
        d_injected_k_[layer],
        payload.data() + kDFlashGpuPersistentHeaderBytes + layer_offset,
        layer_bytes, hipMemcpyHostToDevice, stream_));
    HIP_CHECK(hipMemcpyAsync(d_injected_v_[layer],
                             payload.data() + kDFlashGpuPersistentHeaderBytes +
                                 bytes_per_kind + layer_offset,
                             layer_bytes, hipMemcpyHostToDevice, stream_));
  }
  HIP_CHECK(hipStreamSynchronize(stream_));
  injected_context_len_ = valid_context;
  history_floor_ = 0;
}

void QwenDFlashGpuExecutor::Reset() noexcept {
  try {
    CheckContinuation();
  } catch (...) {
    if (continuation_hooks_)
      continuation_hooks_->WriteFailed();
    return;
  }
  // Attention only reads the valid prefix; new rows overwrite stale KV.
  injected_context_len_ = 0;
  history_floor_ = 0;
}

bool QwenDFlashGpuExecutor::InjectTargetContext(
    std::span<const float> target_features, std::uint32_t position,
    std::uint32_t num_tokens, const DFlashTrace& trace) {
  CheckContinuation();
  const std::size_t width = GetTargetFeaturesSize();
  if (position != injected_context_len_ || position > max_context_ ||
      num_tokens > max_context_ - position ||
      target_features.size() != static_cast<std::size_t>(num_tokens) * width) {
    return false;
  }
  // Only the final attention window survives this injection. Skip complete
  // scratch chunks that it overwrites, keeping the original batch boundaries
  // and absolute RoPE positions for every surviving row.
  const auto expired =
      num_tokens > history_capacity_ ? num_tokens - history_capacity_ : 0U;
  const auto first_chunk =
      (expired / injection_capacity_) * injection_capacity_;
  for (std::uint32_t offset = first_chunk; offset < num_tokens;) {
    const auto count = std::min(injection_capacity_, num_tokens - offset);
    if (!InjectTargetContextChunk(
            target_features.subspan(static_cast<std::size_t>(offset) * width,
                                    static_cast<std::size_t>(count) * width),
            position + offset, count, trace)) {
      return false;
    }
    offset += count;
  }
  return true;
}

bool QwenDFlashGpuExecutor::InjectTargetContextChunk(
    std::span<const float> target_features, std::uint32_t position,
    std::uint32_t num_tokens, const DFlashTrace& trace) {
  const std::size_t enc_in_dim = GetTargetFeaturesSize();
  if (target_features.size() != num_tokens * enc_in_dim ||
      position + num_tokens > max_context_) {
    return false;
  }

  // Upload target features
  const std::size_t bytes = target_features.size() * sizeof(float);
  const auto cpy_err =
      hipMemcpyAsync(d_target_features_, target_features.data(), bytes,
                     hipMemcpyHostToDevice, stream_);
  if (cpy_err != hipSuccess) {
    return false;
  }
  // The caller may reuse pinned prompt rows on every return, including when a
  // later operation throws. Keep the existing wait on the successful path.
  struct DrainContextUpload {
    hipStream_t stream;
    ~DrainContextUpload() { (void)hipStreamSynchronize(stream); }
  } drain{stream_};

  ContextRows lane{*this, position, num_tokens, 0, trace};
  ProjectTargetContext(d_target_features_, num_tokens, std::span(&lane, 1));
  injected_context_len_ =
      std::max(injected_context_len_, position + num_tokens);
  return true;
}

bool QwenDFlashGpuExecutor::InjectTargetContextDevice(
    const float* features, std::uint32_t position, std::uint32_t num_tokens) {
  CheckContinuation();
  if (num_tokens == 0)
    return true;
  if (features == nullptr || position > max_context_ ||
      num_tokens > max_context_ - position) {
    return false;
  }
  // Rows before `position` that this cache holds are not known to precede
  // it in the same sequence: attend from `position` on.
  if (position != injected_context_len_)
    history_floor_ = position;
  // Later blocks start at position + num_tokens or after; they attend only
  // the final window, which never reaches the skipped rows.
  const auto expired =
      num_tokens > history_capacity_ ? num_tokens - history_capacity_ : 0U;
  const std::size_t width = GetTargetFeaturesSize();
  for (std::uint32_t offset = expired; offset < num_tokens;) {
    const auto count = std::min(injection_capacity_, num_tokens - offset);
    ContextRows lane{*this, position + offset, count, 0, {}};
    ProjectTargetContext(features + std::size_t{offset} * width, count,
                         std::span(&lane, 1));
    offset += count;
  }
  injected_context_len_ = position + num_tokens;
  return true;
}

void QwenDFlashGpuExecutor::ProjectTargetContext(
    const float* features, std::size_t rows,
    std::span<const ContextRows> lanes) {
  const auto& weights = model_->GetWeights();
  const auto& cfg = model_->GetConfig();
  const std::size_t kv = std::size_t{cfg.num_key_value_heads} * cfg.head_dim;
  RunInjectGemm(weights.fc_projection, features, d_fused_features_, rows,
                cfg.hidden_size, GetTargetFeaturesSize());
  LaunchBatchedRMSNorm(
      d_fused_features_, static_cast<const float*>(weights.fc_norm.data),
      d_block_normed_, nullptr, rows, cfg.hidden_size, 1e-6F, stream_);
  for (const auto& lane : lanes)
    if (lane.trace && lane.count)
      TraceTensor(lane.trace,
                  "context." + std::to_string(lane.position) + ".normalized",
                  d_block_normed_ + lane.first * cfg.hidden_size,
                  std::size_t{lane.count} * cfg.hidden_size, stream_);
  for (std::size_t i = 0; i < weights.layers.size(); ++i) {
    const auto& layer = weights.layers[i].transformer;
    if (layer.attn_k.data && layer.attn_v.data) {
      RunInjectGemm(layer.attn_k, d_block_normed_, d_k_block_, rows, kv,
                    cfg.hidden_size);
      RunInjectGemm(layer.attn_v, d_block_normed_, d_v_block_, rows, kv,
                    cfg.hidden_size);
    }
    for (const auto& lane : lanes) {
      if (!lane.count)
        continue;
      auto& e = lane.executor;
      auto* key = d_k_block_ + lane.first * kv;
      auto* value = d_v_block_ + lane.first * kv;
      if (layer.attn_k_norm.data)
        NormalizeAndRotateQK(nullptr, key, nullptr,
                             static_cast<const float*>(layer.attn_k_norm.data),
                             cfg, 0, lane.count, lane.position, stream_);
      else
        LaunchBatchedRoPE(nullptr, key, lane.count, 0, cfg.num_key_value_heads,
                          cfg.head_dim, cfg.rotary_dim, lane.position,
                          cfg.rope_theta, stream_);
      if (lane.trace) {
        const auto prefix = "context." + std::to_string(lane.position) + "." +
                            std::to_string(i) + ".";
        TraceTensor(lane.trace, prefix + "k", key, lane.count * kv, stream_);
        TraceTensor(lane.trace, prefix + "v", value, lane.count * kv, stream_);
      }
      for (unsigned offset = 0; offset < lane.count;) {
        const auto slot = (lane.position + offset) % e.history_capacity_;
        const auto count =
            std::min(lane.count - offset, e.history_capacity_ - slot);
        const auto bytes = count * kv * sizeof(float);
        HIP_CHECK(hipMemcpyAsync(e.d_injected_k_[i] + slot * kv,
                                 key + offset * kv, bytes,
                                 hipMemcpyDeviceToDevice, stream_));
        HIP_CHECK(hipMemcpyAsync(e.d_injected_v_[i] + slot * kv,
                                 value + offset * kv, bytes,
                                 hipMemcpyDeviceToDevice, stream_));
        offset += count;
      }
    }
  }
}

kernels::DFlashSampling QwenDFlashGpuExecutor::PrepareDraftSampling(
    const sampling::SamplerState* sampler, hipStream_t stream) {
  kernels::DFlashSampling result;
  if (sampler == nullptr)
    return result;
  const auto& config = sampler->config();
  // The Han set is resident, so it survives the scratch-capacity fallback.
  kernels::DFlashSampling han;
  const auto vocab_size = model_->GetConfig().GenerationVocabSize();
  if (config.han_bias() != 0) {
    han.han_tokens = han_tokens_.Get(config.han_tokens, vocab_size, stream);
    han.han_bias = static_cast<float>(sampler->han_bias());
    han.han_answer_bias = static_cast<float>(config.han_bias());
  }
  // The logit-bias rows are resident too, as the Han set.
  if (config.logit_bias_active()) {
    han.logit_bias = logit_bias_.Row(*sampler, vocab_size, stream);
    han.answer_logit_bias = logit_bias_.Row(
        config.logit_bias, config.logit_bias->answer.get(), vocab_size, stream);
  }
  // While reasoning under a scoped Han offset or logit bias, a proposed end
  // token switches later proposals to the answer offsets. Drafts only rank
  // with them; the target rows verify with each row's exact sampler state.
  if ((han.han_bias != han.han_answer_bias ||
       han.logit_bias != han.answer_logit_bias) &&
      config.reasoning_budget) {
    for (const auto end : config.reasoning_budget->ends) {
      if (han.han_end_count == std::size(han.han_ends))
        break;
      han.han_ends[han.han_end_count++] = end;
    }
  }
  result = han;
  // The selector already restricts q to a small lattice. Filtering that
  // lattice a second time lost useful coverage on short sampled completions.
  result.repeat_penalty = config.repeat_penalty;
  result.frequency_penalty = config.frequency_penalty;
  result.presence_penalty = config.presence_penalty;
  result.repeat_last_n =
      std::min<std::size_t>(config.repeat_last_n, max_context_);
  const auto penalties =
      config.frequency_penalty != 0.0F || config.presence_penalty != 0.0F
          ? sampler->penalties()
          : std::span<const sampling::TokenPenalty>{};
  const auto history = config.repeat_penalty != 1.0F
                           ? sampler->history()
                           : std::span<const tokenization::TokenId>{};
  const auto bytes = penalties.size_bytes() + history.size_bytes();
  const auto capacity = std::size_t{injection_capacity_} *
                        GetTargetFeaturesSize() * sizeof(float);
  // Context projection has finished; reuse its input scratch for this proposal.
  // An unusually large policy can always retain the original valid q.
  if (bytes > capacity)
    return han;
  if (!penalties.empty()) {
    HIP_CHECK(hipMemcpyAsync(d_target_features_, penalties.data(),
                             penalties.size_bytes(), hipMemcpyHostToDevice,
                             stream));
    result.penalties =
        reinterpret_cast<const sampling::TokenPenalty*>(d_target_features_);
    result.penalty_count = penalties.size();
  }
  if (!history.empty()) {
    auto* destination = reinterpret_cast<std::byte*>(d_target_features_) +
                        penalties.size_bytes();
    HIP_CHECK(hipMemcpyAsync(destination, history.data(), history.size_bytes(),
                             hipMemcpyHostToDevice, stream));
    result.history =
        reinterpret_cast<const tokenization::TokenId*>(destination);
    result.history_count = history.size();
  }
  return result;
}

std::vector<tokenization::TokenId> QwenDFlashGpuExecutor::ForwardBlock(
    tokenization::TokenId anchor_token, std::uint32_t current_pos,
    std::uint32_t draft_count, float temperature,
    std::span<const float> sample_uniforms, std::vector<float>* out_confidences,
    std::vector<tokenization::TokenId>* out_candidate_ids,
    std::vector<float>* out_candidate_probabilities, const DFlashTrace& trace,
    const sampling::SamplerState* sampler) {
  QwenDFlashBlockRequest request{
      this,
      anchor_token,
      current_pos,
      draft_count,
      temperature,
      sample_uniforms,
      trace,
      sampler,
      out_confidences,
      out_candidate_ids || out_candidate_probabilities};
  auto proposals = ForwardBlockBatch(std::span(&request, 1));
  auto& proposal = proposals.front();
  if (out_candidate_ids)
    *out_candidate_ids = std::move(proposal.candidate_ids);
  if (out_candidate_probabilities)
    *out_candidate_probabilities = std::move(proposal.candidate_probabilities);
  return std::move(proposal.tokens);
}

}  // namespace gufo::hip
#endif  // defined(ENGINE_ENABLE_HIP)
