#if defined(ENGINE_ENABLE_HIP)
#include <algorithm>
#include <cstdlib>
#include <stdexcept>

#include "src/core/hip/hip_utils.hpp"
#include "src/kernels/rocm/gemm/prefill_fp16.hpp"
#include "src/models/qwen/gemm_route.hpp"
#include "src/models/qwen/hip/detail/attention_policy.hpp"
#include "src/models/qwen/hip/detail/telemetry.hpp"
#include "src/models/qwen/hip/executor.hpp"
#include "src/models/qwen/hip/exl3_dispatch.hpp"
#include "src/models/qwen/hip/lora.hpp"
#include "src/models/qwen/hip/ops.hpp"
#include "src/models/qwen/hip/ops/abliteration.hpp"
#include "src/models/qwen/hip/ops/hadamard.hpp"
#include "src/models/qwen/hip/output_head.hpp"

namespace gufo::hip {
namespace {
bool UseQwen27bFp16Prefill(const models::QwenModelWeights& weights,
                           std::size_t batch) {
  const auto& config = weights.config;
  // Large Qwen27B low-bit prefill is qualified independently from the Q8
  // target and from the small-batch decode/verification kernels.
  if (batch < 1024 || config.hidden_size != 5120 ||
      config.intermediate_size != 17408 || config.num_layers != 64 ||
      config.AttentionSize() != 6144 || config.ssm_inner_size != 6144)
    return false;
  const auto supported = [](const models::QwenTensorRef& tensor) {
    return tensor.type == core::GgmlType::kQ8_0 ||
           detail::IsNativeWmmaQuant(tensor.type);
  };
  bool low_bit_ffn = false;
  for (const auto& layer : weights.layers) {
    if (!supported(layer.ffn_gate) || !supported(layer.ffn_up) ||
        !supported(layer.ffn_down))
      return false;
    low_bit_ffn |= detail::IsNativeWmmaQuant(layer.ffn_gate.type) ||
                   detail::IsNativeWmmaQuant(layer.ffn_up.type) ||
                   detail::IsNativeWmmaQuant(layer.ffn_down.type);
    if (layer.is_full_attention) {
      if (!supported(layer.attn_q) || !supported(layer.attn_k) ||
          !supported(layer.attn_v) || !supported(layer.attn_output))
        return false;
    } else if (!supported(layer.attn_qkv) || !supported(layer.attn_gate) ||
               !supported(layer.ssm_alpha) || !supported(layer.ssm_beta) ||
               !supported(layer.ssm_out))
      return false;
  }
  return low_bit_ffn;
}
}  // namespace

bool QwenGpuExecutor::UsesFp16Prefill(std::size_t batch) const {
  return UseQwen27bFp16Prefill(weights_, batch);
}

tokenization::TokenId QwenGpuExecutor::ForwardPromptChunk(
    std::span<const tokenization::TokenId> prompt_tokens,
    std::uint32_t start_pos, bool compute_logits) {
  CheckReset();
  const auto& config = weights_.config;
  const std::size_t hidden_size = config.hidden_size;
  const std::size_t intermediate_size = config.intermediate_size;
  const std::size_t batch_size = prompt_tokens.size();
  const std::size_t attention_size = config.AttentionSize();
  const std::size_t kv_size =
      static_cast<std::size_t>(config.num_key_value_heads) * config.head_dim;
  const std::size_t q_projection_size = 2 * attention_size;
  const std::size_t ssm_qkv_size = config.SsmQkvSize();
  const std::size_t ssm_inner_size = config.ssm_inner_size;
  const std::size_t time_step_rank = config.ssm_time_step_rank;
  const float eps = 1e-6F;

  if (batch_size == 0) {
    return 0;
  }
  if (batch_size > arena_.GetMaxBatch()) {
    throw std::length_error("prompt chunk exceeds the GPU batch length");
  }
  models::qwen::ContinuationWrite write(
      continuation_hooks_, start_pos,
      start_pos + static_cast<std::uint32_t>(batch_size));
  auto scratch = arena_.GetScratchView(batch_size);
  const auto attention_workspace =
      arena_.GetScratchView(arena_.GetMaxBatch()).ffn;
  // KVarN: a short chunk runs as a pass (its rows as decode steps); a longer
  // one packs the prefix for the prefill WMMA. Either way the groups that
  // ended before the chunk are quantized first.
  const auto kvarn_rows = static_cast<std::uint32_t>(batch_size);
  const bool kvarn_pass =
      arena_.UsesKvarn() &&
      UseKvarnPrefillPass(kvarn_rows, KvarnPrefillHeadsPerGroup(
                                          start_pos + kvarn_rows,
                                          attention_workspace.gate.size_bytes(),
                                          attention_workspace.up.size_bytes()));
  const auto kvarn_pass_plan =
      kvarn_pass ? arena_.PrepareKvarnPass(start_pos, kvarn_rows, arena_.stream)
                 : KvarnPassPlan{};
  const auto kvarn_plan =
      arena_.UsesKvarn() && !kvarn_pass
          ? arena_.PrepareKvarnPrefill(start_pos, kvarn_rows, arena_.stream)
          : KvarnPrefillPlan{};
  const std::size_t target_layer_count = arena_.GetTargetLayerCapture().size();
  const std::size_t prompt_capture_offset = h_prompt_hidden_.Size();
  if (capture_prompt_hidden_ && target_layer_count > 0) {
    h_prompt_hidden_.Resize(prompt_capture_offset +
                            batch_size * target_layer_count * hidden_size);
  }

  // 1. Copy prompt token IDs to GPU
  std::vector<std::uint32_t> host_tokens(prompt_tokens.begin(),
                                         prompt_tokens.end());
  HIP_CHECK(hipMemcpyAsync(scratch.decode.prompt_tokens.data(),
                           host_tokens.data(),
                           batch_size * sizeof(std::uint32_t),
                           hipMemcpyHostToDevice, arena_.stream));

  // 2. Batched Embedding lookup: d_hidden [B, hidden_size]
  LaunchBatchedEmbeddingLookup(
      weights_.token_embd.data, weights_.token_embd.type,
      scratch.decode.prompt_tokens.data(), scratch.decode.hidden.data(),
      batch_size, hidden_size, arena_.stream);

  vision_input_.Inject(scratch.decode.hidden.data(), start_pos, batch_size,
                       hidden_size, 1, arena_.stream);

  // ON projects the attention/GDN and MLP writer outputs before their residual
  // add. The FP16 prefill fuses that add into its writer GEMMs; ON keeps the
  // FP16 GEMMs and splits only the add off (see half_writer below).
  const float* abliteration = AbliterationDeviceSettings();
  // Nonzero residual strengths also project the post-layer residual.
  const float* abliteration_residual = AbliterationResidualDeviceSettings();
  const auto project = [&](float* rows, std::uint32_t layer, bool mlp) {
    if (abliteration != nullptr)
      LaunchQwenAbliterateRows(
          rows, model_->AbliterationDirections(), abliteration, layer, mlp,
          config.num_layers, static_cast<std::uint32_t>(batch_size),
          static_cast<std::uint32_t>(hidden_size), arena_.stream);
  };
  // LoRA (inactive while OFF): the deltas after every adapted matrix, from
  // its input rows as the route leaves them. The FP32 prefill routes
  // materialise each matrix's F32 input and output rows. The FP16 prefill
  // keeps inputs as F16 rows (the hooks read those) and folds the writers'
  // residual add into the GEMM (their deltas then add to the residual rows,
  // which is the same sum); an adapted gate or up projection takes its
  // F32 output rows apart from the paired SwiGLU GEMM.
  using R = adapt::MatrixRole;
  const QwenLoraPass lora = LoraPass();
  const bool half_prefill = UseQwen27bFp16Prefill(weights_, batch_size);
  // An FP16 writer GEMM (attn_output, ssm_out, ffn_down) over `rows` rows of
  // `hidden_rows` from F16 input rows `input`, with `role`'s LoRA delta
  // (pass rows from `first_row`). OFF adds it to the residual in the GEMM
  // epilogue. ON stores the writer rows, adds the delta, projects them, then
  // adds them.
  const auto half_writer = [&](const models::QwenTensorRef& w,
                               const void* input, float* hidden_rows,
                               std::size_t rows, std::size_t k,
                               std::uint32_t layer, bool mlp, R role,
                               std::size_t first_row) {
    const auto* x = static_cast<const __half*>(input);
    const auto n = static_cast<std::uint32_t>(rows);
    const auto first = static_cast<std::uint32_t>(first_row);
    if (abliteration == nullptr) {
      LaunchBatchedQuantGEMMResidualFp16(w.type, w.data, input, hidden_rows,
                                         rows, hidden_size, k, arena_.stream);
      lora.After(role, layer, x, k, hidden_rows, hidden_size, n, first);
      return;
    }
    float* const writer = mlp ? arena_.d_ffn_out : arena_.d_attn_out;
    LaunchBatchedQuantGEMMFp16(w.type, w.data, input, writer, rows, hidden_size,
                               k, arena_.stream);
    lora.After(role, layer, x, k, writer, hidden_size, n, first);
    LaunchQwenAbliterateRows(
        writer, model_->AbliterationDirections(), abliteration, layer, mlp,
        config.num_layers, static_cast<std::uint32_t>(rows),
        static_cast<std::uint32_t>(hidden_size), arena_.stream);
    LaunchBatchedResidualAdd(hidden_rows, writer, hidden_rows, rows,
                             hidden_size, arena_.stream);
  };
  const auto gemm_weight = [&](const models::QwenTensorRef& w,
                               const void* bf16_input, const float* fp32_input,
                               float* output, std::size_t m, std::size_t k,
                               const void* q8_act = nullptr) {
    if (IsExl3(w)) {
      // EXL3 projections read the FP32 activation (no EXL3 tensor is Q8 or
      // FP16-prefill eligible, so every producer wrote it).
      LaunchExl3Projection(w, fp32_input, batch_size, output,
                           arena_.Exl3Scratch(), arena_.stream, 0, 0,
                           Exl3Pass::kPrefill);
      return;
    }
    if (half_prefill) {
      LaunchBatchedQuantGEMMFp16(w.type, w.data, bf16_input, output, batch_size,
                                 m, k, arena_.stream);
      return;
    }
    const auto resolution = models::qwen::ResolveQwenGemmRoute(
        {.type = w.type,
         .batch_size = batch_size,
         .m = m,
         .k = k,
         .mode = models::qwen::QwenGemmMode::kHipPrefill});
    if (!resolution.accepted()) {
      std::abort();
    }
    switch (resolution.route) {
      case models::qwen::QwenGemmRoute::kHipPrefillBf16Fp32:
        // Preserve FP32 activation precision and a fixed reduction order.
        LaunchExactBf16GEMMFp32SmallBatch(w.data, fp32_input, output,
                                          batch_size, m, k, arena_.stream);
        return;
      case models::qwen::QwenGemmRoute::kHipPrefillF32Blas:
        LaunchHipblasGEMM(arena_.hipblas_handle, w.data, false, fp32_input,
                          output, batch_size, m, k, arena_.d_scratch_bf16,
                          arena_.stream);
        return;
      case models::qwen::QwenGemmRoute::kHipPrefillQuantDirect: {
        if (w.type == core::GgmlType::kQ8_0 ||
            detail::IsNativeWmmaQuant(w.type)) {
          // Route Q8_0 and every K-quant/IQ format the UD-Q4_K_XL shard uses
          // through the native W-quant x A8 WMMA matrix-core kernel with zero
          // scratch dequantization. Without the second half of this condition
          // the K-quants fell into the branch below, which dequantizes the
          // whole weight matrix to a BF16 scratch buffer and then runs a BF16
          // hipBLASLt GEMM -- paying the dequant AND giving up the 2x matrix
          // -core throughput of the int8 path.
          if (q8_act != nullptr) {
            LaunchBatchedQuantGEMMPreQuantized(w.type, w.data, q8_act, output,
                                               batch_size, m, k, arena_.stream);
          } else {
            LaunchBatchedQuantGEMM(w.type, w.data, bf16_input, output,
                                   batch_size, m, k, arena_.stream);
          }
        } else if (batch_size > 1) {
          LaunchDequantizeToBf16(w.type, w.data, arena_.d_weights_bf16, m * k,
                                 arena_.stream);
          if (arena_.hipblaslt_gemm != nullptr && m >= 1024 && k >= 1024 &&
              arena_.hipblaslt_gemm->RunBf16(arena_.d_weights_bf16, bf16_input,
                                             output, batch_size, m, k,
                                             arena_.stream)) {
            // hipBLASLt executed successfully
          } else {
            LaunchHipblasGEMMBF16(arena_.hipblas_handle, arena_.d_weights_bf16,
                                  bf16_input, output, batch_size, m, k,
                                  arena_.stream);
          }
        } else {
          LaunchBatchedQuantGEMM(w.type, w.data, bf16_input, output, batch_size,
                                 m, k, arena_.stream);
        }
        return;
      }
      default:
        std::abort();
    }
  };

  // 3. Layer stack. One recurrent pass per chunk.
  const auto recurrent_state = arena_.BeginRecurrentWrite();
  for (std::uint32_t l = 0; l < config.num_layers; ++l) {
    PrefillLayerCheckpoint(l);
    const auto& layer = weights_.layers[l];
    // Rotated input groups (null when unrotated). Every producer below
    // writes the rotated row in each format its consumers read.
    const auto& rotation = layer.rotation;
    // Cache updates retain every row. The final layer's query/FFN outputs
    // only feed the last token unless this layer is explicitly captured.
    // Keep its original 256-token GEMM tile, including the original tail mask
    // and FP16 rounding boundaries.
    const bool final_output_tile =
        half_prefill && l + 1 == config.num_layers &&
        (!capture_prompt_hidden_ ||
         (target_layer_count != 0 &&
          !arena_.GetTargetLayerCaptureIndex(l).has_value()));
    const std::size_t output_first_row =
        final_output_tile ? ((batch_size - 1) / 256) * 256 : 0;
    const std::size_t output_rows = batch_size - output_first_row;
    float* const output_hidden =
        arena_.d_hidden + output_first_row * hidden_size;
    const auto route_resolution = ResolveQwenLayerRouteWithReasons(
        policy_, QwenExecutionMode::kPrefill, layer.is_full_attention);
    const auto& route_plan = route_resolution.plan;
    detail::EmitQwenRouteResolution(
        "prefill", l, layer.is_full_attention ? "attention" : "ssm",
        route_plan.Fingerprint(),
        static_cast<std::uint32_t>(route_resolution.rejected));

    // opt-q4kxl: "reads the tiled Q8_1 activation" is the property every gate
    // below actually cares about, and it is no longer synonymous with Q8_0.
    // The K-quant/IQ formats in the UD-Q4_K_XL shard take the same
    // pre-quantized WMMA route, so they must drive the same fusion decisions --
    // a gate left at `== kQ8_0` would leave the activation buffer unwritten
    // under a route that reads it.
    const auto reads_q8_act = [&](const models::QwenTensorRef& w) {
      return !half_prefill && (w.type == core::GgmlType::kQ8_0 ||
                               detail::IsNativeWmmaQuant(w.type));
    };
    const auto is_q8 = reads_q8_act;
    // opt-c173-norm-quant: when every projection reading a norm is Q8_0 the
    // FP32 normed row and the BF16 staging copy are both dead, so the norm can
    // write the tiled Q8_1 activation directly and skip two round trips.
    // An adapted input projection reads the FP32 normed rows.
    const bool lora_attn_in =
        lora.AdaptsAny({R::kAttnQ, R::kAttnK, R::kAttnV, R::kAttnQkv,
                        R::kAttnGate, R::kSsmAlpha, R::kSsmBeta},
                       l);
    const bool lora_ffn_in = lora.AdaptsAny({R::kFfnGate, R::kFfnUp}, l);
    const bool lora_ffn_down = lora.Adapts(R::kFfnDown, l);
    const bool norm_feeds_q8_only =
        !lora_attn_in && IsFusedRMSNormQuantizeQ8_1Supported(hidden_size) &&
        (layer.is_full_attention
             ? (is_q8(layer.attn_q) && is_q8(layer.attn_k) &&
                is_q8(layer.attn_v))
             : (is_q8(layer.attn_qkv) && is_q8(layer.attn_gate) &&
                is_q8(layer.ssm_alpha) && is_q8(layer.ssm_beta)));
    // Where these hold, the BF16 and FP32 buffers passed to gemm_weight below
    // are stale: the route for a Q8_0 tensor always reads the quantized
    // activation, and the flags are exactly the condition that every consumer
    // is Q8_0, so no route can reach them.
    const bool ffn_feeds_q8_only =
        !lora_ffn_in && IsFusedRMSNormQuantizeQ8_1Supported(hidden_size) &&
        is_q8(layer.ffn_gate) && is_q8(layer.ffn_up);

    // Pre-layer RMSNorm (generates BF16 into d_scratch_bf16 directly)
    if (half_prefill) {
      if (rotation.attn_in != nullptr) {
        LaunchBatchedRMSNormRotatedFp16(
            arena_.d_hidden, static_cast<const float*>(layer.attn_norm.data),
            arena_.d_scratch_bf16, batch_size, hidden_size, eps,
            rotation.attn_in, arena_.stream);
      } else {
        LaunchBatchedRMSNormFp16(
            arena_.d_hidden, nullptr,
            static_cast<const float*>(layer.attn_norm.data), nullptr,
            arena_.d_scratch_bf16, batch_size, hidden_size, eps, arena_.stream);
      }
    } else if (norm_feeds_q8_only) {
      if (rotation.attn_in != nullptr) {
        LaunchBatchedFusedRMSNormRotateQuantizeQ8_1(
            arena_.d_hidden, /*residual=*/nullptr,
            static_cast<const float*>(layer.attn_norm.data),
            /*sum_out=*/nullptr, arena_.d_scratch_q8_act, batch_size,
            hidden_size, eps, rotation.attn_in, arena_.stream);
      } else {
        LaunchBatchedFusedRMSNormQuantizeQ8_1(
            arena_.d_hidden, /*residual=*/nullptr,
            static_cast<const float*>(layer.attn_norm.data),
            /*sum_out=*/nullptr, arena_.d_scratch_q8_act, batch_size,
            hidden_size, eps, arena_.stream);
      }
    } else if (rotation.attn_in != nullptr) {
      LaunchBatchedRMSNormRotated(
          arena_.d_hidden, static_cast<const float*>(layer.attn_norm.data),
          arena_.d_normed, arena_.d_scratch_bf16, batch_size, hidden_size, eps,
          rotation.attn_in, arena_.stream);
    } else {
      LaunchBatchedRMSNorm(arena_.d_hidden,
                           static_cast<const float*>(layer.attn_norm.data),
                           arena_.d_normed, arena_.d_scratch_bf16, batch_size,
                           hidden_size, eps, arena_.stream);
    }

    // An attention/GDN input projection's delta from the normed rows: F32
    // rows, or the FP16 prefill's F16 rows (q/k/v, qkv, gate, alpha and beta
    // read every row of the chunk).
    const auto attn_in_lora = [&](R role, float* y, std::size_t ldy) {
      const auto rows = static_cast<std::uint32_t>(batch_size);
      if (half_prefill)
        lora.After(role, l, static_cast<const __half*>(arena_.d_scratch_bf16),
                   hidden_size, y, ldy, rows);
      else
        lora.After(role, l, arena_.d_normed, hidden_size, y, ldy, rows);
    };
    if (layer.is_full_attention) {
      // The quantized activation is read only by Q8_0 projections; when q/k/v
      // are all BF16 (as in the Q8_K_XL artifact) nothing consumes it, and when
      // they are all Q8_0 the fused norm already wrote it.
      if (!norm_feeds_q8_only &&
          (reads_q8_act(layer.attn_q) || reads_q8_act(layer.attn_k) ||
           reads_q8_act(layer.attn_v))) {
        LaunchQuantizeActivationQ8_1(arena_.d_scratch_bf16,
                                     arena_.d_scratch_q8_act, batch_size,
                                     hidden_size, arena_.stream);
      }
      gemm_weight(layer.attn_q, arena_.d_scratch_bf16, arena_.d_normed,
                  arena_.d_ssm_qkv, q_projection_size, hidden_size,
                  arena_.d_scratch_q8_act);
      gemm_weight(layer.attn_k, arena_.d_scratch_bf16, arena_.d_normed,
                  arena_.d_k, kv_size, hidden_size, arena_.d_scratch_q8_act);
      gemm_weight(layer.attn_v, arena_.d_scratch_bf16, arena_.d_normed,
                  arena_.d_v, kv_size, hidden_size, arena_.d_scratch_q8_act);

      attn_in_lora(R::kAttnQ, arena_.d_ssm_qkv, q_projection_size);
      attn_in_lora(R::kAttnK, arena_.d_k, kv_size);
      attn_in_lora(R::kAttnV, arena_.d_v, kv_size);
      LaunchBatchedUnpackQG(arena_.d_ssm_qkv, arena_.d_q, arena_.d_ssm_gate,
                            batch_size, config.num_attention_heads,
                            config.head_dim, arena_.stream);

      const std::size_t total_k = arena_.GetAttentionKvPlaneElements();
      const std::uint32_t attn_layer_idx = l / config.full_attention_interval;

      // QK-Norm + RoPE + KV-cache write fused into one kernel
      // (opt-c010-qk-rope-kv). The unfused chain stays wired behind the policy
      // toggle as the independent reference.
      const bool fused_qknorm_rope_kv =
          route_plan.fuse_qk_norm_rope_kv &&
          detail::IsFusedQkNormSupported(config.head_dim);
      if (fused_qknorm_rope_kv) {
        LaunchBatchedFusedQKNormRoPEKvWrite(
            arena_.d_q, arena_.d_k, arena_.d_v,
            static_cast<const float*>(layer.attn_q_norm.data),
            static_cast<const float*>(layer.attn_k_norm.data), arena_.d_q,
            arena_.d_k, arena_.d_kv_cache,
            OffsetIfPresent(arena_.d_kv_cache, total_k),
            arena_.d_attention_kv_f16,
            OffsetIfPresent(
                static_cast<std::uint16_t*>(arena_.d_attention_kv_f16),
                total_k),
            arena_.GetKvBlockTable(), attn_layer_idx, start_pos, batch_size,
            arena_.GetMaxContext(), config.num_attention_heads,
            config.num_key_value_heads, config.head_dim, config.rotary_dim,
            config.rope_theta, eps, arena_.stream, vision_input_.rope());
      } else {
        if (!layer.attn_q_norm.empty()) {
          LaunchBatchedPerHeadRMSNorm(
              arena_.d_q, static_cast<const float*>(layer.attn_q_norm.data),
              arena_.d_q, batch_size, config.num_attention_heads,
              config.head_dim, eps, arena_.stream);
        }
        if (!layer.attn_k_norm.empty()) {
          LaunchBatchedPerHeadRMSNorm(
              arena_.d_k, static_cast<const float*>(layer.attn_k_norm.data),
              arena_.d_k, batch_size, config.num_key_value_heads,
              config.head_dim, eps, arena_.stream);
        }

        LaunchBatchedRoPE(
            arena_.d_q, arena_.d_k, batch_size, config.num_attention_heads,
            config.num_key_value_heads, config.head_dim, config.rotary_dim,
            start_pos, config.rope_theta, arena_.stream, vision_input_.rope());
      }

      const std::size_t visible_context =
          static_cast<std::size_t>(start_pos) + batch_size;
      // One masked WMMA pass covers the visible prefix and causal diagonal.
      // Unsupported shapes use the tiled or scalar fallback below.
      // opt-c180-kv-resync: the fused QK-norm/RoPE kernel above already wrote
      // this chunk's K and V into the selected canonical cache plane. Earlier
      // chunks and all three decode paths maintain that same plane. The
      // attention launcher's own pack pass would therefore rewrite identical
      // bytes, and an FP16 prefix sync would reconvert a prefix that already
      // matches -- work that grows linearly with depth. The unfused fallback
      // below only applies RoPE in place and never touches the cache, so it
      // still needs the pack.
      if (kvarn_pass) {
        // Every row, as a decode step at its position; a chunk this short
        // has no output tile to skip (output_first_row is zero).
        LaunchKvarnPassAttention(arena_.d_q, arena_.d_k, arena_.d_v,
                                 arena_.d_ssm_gate, arena_.GetKvarnView(),
                                 arena_.d_ssm_out, attn_layer_idx, start_pos,
                                 kvarn_rows, kvarn_pass_plan,
                                 arena_.GetKvarnScratch(), arena_.stream);
      } else if (arena_.UsesKvarn()) {
        // KVarN: earlier rows dequantized into the WMMA workspaces, the
        // chunk's own rows as FP16; then the chunk is stored.
        LaunchKvarnPrefillAttention(
            arena_.d_q, arena_.d_k, arena_.d_v, arena_.d_ssm_gate,
            arena_.GetKvarnView(), arena_.d_ssm_out, attn_layer_idx, start_pos,
            static_cast<std::uint32_t>(batch_size), kvarn_plan,
            attention_workspace.gate, attention_workspace.up,
            arena_.GetKvarnStaging(), output_first_row, arena_.stream);
      } else {
        const bool kv_already_written = fused_qknorm_rope_kv;
        const bool wmma_attention = LaunchQwenWmmaAttention(
            arena_.d_q, arena_.d_k, arena_.d_v, arena_.d_ssm_gate,
            arena_.d_kv_cache, OffsetIfPresent(arena_.d_kv_cache, total_k),
            arena_.d_attention_kv_f16,
            OffsetIfPresent(
                static_cast<std::uint16_t*>(arena_.d_attention_kv_f16),
                total_k),
            arena_.GetKvBlockTable(), arena_.d_ssm_out, attn_layer_idx,
            start_pos, batch_size, arena_.GetMaxContext(),
            config.num_attention_heads, config.num_key_value_heads,
            config.head_dim, arena_.stream,
            /*lse_out=*/nullptr, /*key_begin=*/0,
            /*skip_kv_write=*/kv_already_written, attention_workspace.gate,
            attention_workspace.up, output_first_row);
        if (wmma_attention) {
          detail::EmitAttentionDispatch("prefill_wmma", "");
        }

        if (!wmma_attention) {
          bool tiled_attention = false;
          detail::DispatchPrefillAttention(
              visible_context,
              [&] {
                tiled_attention = LaunchBatchedAttentionTile(
                    arena_.d_q, arena_.d_k, arena_.d_v, arena_.d_ssm_gate,
                    arena_.d_kv_cache,
                    OffsetIfPresent(arena_.d_kv_cache, total_k),
                    arena_.d_attention_kv_f16,
                    OffsetIfPresent(
                        static_cast<std::uint16_t*>(arena_.d_attention_kv_f16),
                        total_k),
                    arena_.GetKvBlockTable(), arena_.d_ssm_out, attn_layer_idx,
                    start_pos, batch_size, arena_.GetMaxContext(),
                    config.num_attention_heads, config.num_key_value_heads,
                    config.head_dim, arena_.stream);
                return tiled_attention;
              },
              [&] {
                LaunchBatchedAttention(
                    arena_.d_q, arena_.d_k, arena_.d_v, arena_.d_ssm_gate,
                    arena_.d_kv_cache,
                    OffsetIfPresent(arena_.d_kv_cache, total_k),
                    arena_.d_attention_kv_f16,
                    OffsetIfPresent(
                        static_cast<std::uint16_t*>(arena_.d_attention_kv_f16),
                        total_k),
                    arena_.GetKvBlockTable(), arena_.d_ssm_out, attn_layer_idx,
                    start_pos, batch_size, arena_.GetMaxContext(),
                    config.num_attention_heads, config.num_key_value_heads,
                    config.head_dim, arena_.stream, fused_qknorm_rope_kv);
              });
          if (tiled_attention) {
            detail::EmitAttentionDispatch("prefill_tiled", "");
          } else if (!detail::BatchedAttentionScoresFitLds(visible_context)) {
            detail::EmitAttentionDispatch(
                arena_.d_kv_cache != nullptr ? "prefill_online_fp32"
                                             : "prefill_online_fp16",
                "prefill_baseline: score_rows_exceed_lds");
          } else {
            detail::EmitAttentionDispatch(
                "prefill_baseline",
                detail::ShouldAttemptOptimizedAttention(visible_context)
                    ? "prefill_tiled: rejected"
                    : "prefill_tiled: below_threshold");
          }
        }
      }

      // A rotated attn_output input: rotate the FP32 attention rows in place;
      // every conversion below then encodes the rotated row.
      if (rotation.attn_out_in != nullptr) {
        LaunchRotateRowsFp32(
            arena_.d_ssm_out + output_first_row * attention_size,
            rotation.attn_out_in, output_rows, attention_size, arena_.stream);
      }

      // opt-c172-fp32-quant: the Q8_0 route reads only the quantized
      // activation, so the BF16 staging buffer is dead. Quantizing straight
      // from FP32 drops one launch and one round trip (about 75 MB per layer
      // at batch 2048) and keeps the activation's full precision going into the
      // Q8_1 codes instead of rounding to BF16 first.
      if (half_prefill) {
        LaunchFloatToFp16(arena_.d_ssm_out + output_first_row * attention_size,
                          arena_.d_scratch_bf16, output_rows * attention_size,
                          arena_.stream);
      } else if (reads_q8_act(layer.attn_output)) {
        LaunchQuantizeActivationQ8_1FromFp32(
            arena_.d_ssm_out, arena_.d_scratch_q8_act, batch_size,
            attention_size, arena_.stream);
      } else {
        LaunchFloatToBfloat16(arena_.d_ssm_out, arena_.d_scratch_bf16,
                              batch_size * attention_size, arena_.stream);
        LaunchQuantizeActivationQ8_1(arena_.d_scratch_bf16,
                                     arena_.d_scratch_q8_act, batch_size,
                                     attention_size, arena_.stream);
      }
      if (half_prefill) {
        half_writer(layer.attn_output, arena_.d_scratch_bf16, output_hidden,
                    output_rows, attention_size, l, false, R::kAttnOut,
                    output_first_row);
      } else {
        gemm_weight(layer.attn_output, arena_.d_scratch_bf16, arena_.d_ssm_out,
                    arena_.d_attn_out, hidden_size, attention_size,
                    arena_.d_scratch_q8_act);
        lora.After(R::kAttnOut, l, arena_.d_ssm_out, attention_size,
                   arena_.d_attn_out, hidden_size,
                   static_cast<std::uint32_t>(batch_size));
      }
    } else {
      if (!half_prefill && !norm_feeds_q8_only) {
        LaunchQuantizeActivationQ8_1(arena_.d_scratch_bf16,
                                     arena_.d_scratch_q8_act, batch_size,
                                     hidden_size, arena_.stream);
      }
      gemm_weight(layer.attn_qkv, arena_.d_scratch_bf16, arena_.d_normed,
                  arena_.d_ssm_qkv, ssm_qkv_size, hidden_size,
                  arena_.d_scratch_q8_act);
      gemm_weight(layer.attn_gate, arena_.d_scratch_bf16, arena_.d_normed,
                  arena_.d_ssm_gate, ssm_inner_size, hidden_size,
                  arena_.d_scratch_q8_act);
      gemm_weight(layer.ssm_alpha, arena_.d_scratch_bf16, arena_.d_normed,
                  arena_.d_alpha_buf, time_step_rank, hidden_size,
                  arena_.d_scratch_q8_act);
      gemm_weight(layer.ssm_beta, arena_.d_scratch_bf16, arena_.d_normed,
                  arena_.d_beta_buf, time_step_rank, hidden_size,
                  arena_.d_scratch_q8_act);
      // Before the replay capture and the recurrence read them.
      attn_in_lora(R::kAttnQkv, arena_.d_ssm_qkv, ssm_qkv_size);
      attn_in_lora(R::kAttnGate, arena_.d_ssm_gate, ssm_inner_size);
      attn_in_lora(R::kSsmAlpha, arena_.d_alpha_buf, time_step_rank);
      attn_in_lora(R::kSsmBeta, arena_.d_beta_buf, time_step_rank);
      if (arena_.IsSsmReplayCaptureActive()) {
        LaunchCaptureBatchedSsmReplay(
            arena_.d_ssm_qkv, arena_.d_alpha_buf, arena_.d_beta_buf,
            arena_.GetSsmReplayCapture(), config.SsmLayerIndex(l), start_pos,
            batch_size, ssm_qkv_size, time_step_rank, arena_.stream);
      }

      // The row-split recurrence parallelizes independent state rows. Its
      // epilogue emits the activation consumed by ssm_out directly.
      // An adapted ssm_out on the FP32 route reads the FP32 (rotated) gated
      // rows.
      const bool ssm_epilogue_q8 = !lora.Adapts(R::kSsmOut, l) &&
                                   reads_q8_act(layer.ssm_out) &&
                                   IsFusedSSMEpilogueQuantizeQ8_1Supported(
                                       config.SsmValueSize(), ssm_inner_size);
      const bool ssm_row_split = detail::ShouldUseSsmRowSplitRecurrence(
          IsDeltaNetRowSplitSupported(config.ssm_state_size,
                                      config.SsmValueSize()),
          arena_.d_ssm_kq_scales != nullptr &&
              arena_.d_ssm_alpha_beta != nullptr);
      if (ssm_row_split) {
        LaunchBatchedSSMConvRecurrenceRowSplit(
            arena_.d_ssm_qkv, static_cast<const float*>(layer.ssm_conv1d.data),
            recurrent_state, arena_.d_conv_out, arena_.d_alpha_buf,
            arena_.d_beta_buf, static_cast<const float*>(layer.ssm_a.data),
            static_cast<const float*>(layer.ssm_dt.data),
            static_cast<const float*>(layer.ssm_norm.data), arena_.d_ssm_gate,
            arena_.d_ssm_out,
            ssm_epilogue_q8 ? arena_.d_scratch_q8_act : nullptr,
            arena_.d_ssm_kq_scales, arena_.d_ssm_alpha_beta,
            config.SsmLayerIndex(l), batch_size, ssm_qkv_size,
            config.ssm_group_count, config.ssm_time_step_rank,
            config.ssm_state_size, config.SsmValueSize(), arena_.stream,
            arena_.GetRecurrentStateStorage(),
            half_prefill ? arena_.d_scratch_bf16 : nullptr,
            rotation.ssm_out_in);
      } else {
        LaunchBatchedSSMConvRecurrence(
            arena_.d_ssm_qkv, static_cast<const float*>(layer.ssm_conv1d.data),
            recurrent_state, arena_.d_conv_out, arena_.d_alpha_buf,
            arena_.d_beta_buf, static_cast<const float*>(layer.ssm_a.data),
            static_cast<const float*>(layer.ssm_dt.data),
            static_cast<const float*>(layer.ssm_norm.data), arena_.d_ssm_gate,
            arena_.d_ssm_out, config.SsmLayerIndex(l), batch_size, ssm_qkv_size,
            config.ssm_group_count, config.ssm_time_step_rank,
            config.ssm_state_size, config.SsmValueSize(), arena_.stream,
            arena_.GetRecurrentStateStorage());
        if (rotation.ssm_out_in != nullptr) {
          LaunchRotateRowsFp32(arena_.d_ssm_out, rotation.ssm_out_in,
                               batch_size, ssm_inner_size, arena_.stream);
        }
      }

      if (half_prefill) {
        if (!ssm_row_split) {
          LaunchFloatToFp16(arena_.d_ssm_out, arena_.d_scratch_bf16,
                            batch_size * ssm_inner_size, arena_.stream);
        }
      } else if (ssm_row_split && ssm_epilogue_q8) {
        // The recurrence epilogue already wrote the quantized activation.
      } else if (reads_q8_act(layer.ssm_out)) {
        LaunchQuantizeActivationQ8_1FromFp32(
            arena_.d_ssm_out, arena_.d_scratch_q8_act, batch_size,
            ssm_inner_size, arena_.stream);
      } else {
        LaunchFloatToBfloat16(arena_.d_ssm_out, arena_.d_scratch_bf16,
                              batch_size * ssm_inner_size, arena_.stream);
        LaunchQuantizeActivationQ8_1(arena_.d_scratch_bf16,
                                     arena_.d_scratch_q8_act, batch_size,
                                     ssm_inner_size, arena_.stream);
      }
      if (half_prefill) {
        half_writer(layer.ssm_out, arena_.d_scratch_bf16, arena_.d_hidden,
                    batch_size, ssm_inner_size, l, false, R::kSsmOut, 0);
      } else {
        gemm_weight(layer.ssm_out, arena_.d_scratch_bf16, arena_.d_ssm_out,
                    arena_.d_attn_out, hidden_size, ssm_inner_size,
                    arena_.d_scratch_q8_act);
        lora.After(R::kSsmOut, l, arena_.d_ssm_out, ssm_inner_size,
                   arena_.d_attn_out, hidden_size,
                   static_cast<std::uint32_t>(batch_size));
      }
    }
    // Every FP32 branch below adds d_attn_out to the residual; the FP16
    // writer above already projected and added it.
    if (!half_prefill)
      project(arena_.d_attn_out, l, false);

    if (half_prefill) {
      if (rotation.ffn_in != nullptr) {
        LaunchBatchedRMSNormRotatedFp16(
            output_hidden, static_cast<const float*>(layer.ffn_norm.data),
            arena_.d_scratch_bf16, output_rows, hidden_size, eps,
            rotation.ffn_in, arena_.stream);
      } else {
        LaunchBatchedRMSNormFp16(output_hidden, nullptr,
                                 static_cast<const float*>(layer.ffn_norm.data),
                                 nullptr, arena_.d_scratch_bf16, output_rows,
                                 hidden_size, eps, arena_.stream);
      }
    } else if (ffn_feeds_q8_only) {
      // The post-attention residual add folds into the norm: one pass reads the
      // hidden state and the attention output, writes the updated hidden state
      // for the next residual link, and emits the Q8_1 activation.
      if (rotation.ffn_in != nullptr) {
        LaunchBatchedFusedRMSNormRotateQuantizeQ8_1(
            arena_.d_hidden, arena_.d_attn_out,
            static_cast<const float*>(layer.ffn_norm.data), arena_.d_hidden,
            arena_.d_scratch_q8_act, batch_size, hidden_size, eps,
            rotation.ffn_in, arena_.stream);
      } else {
        LaunchBatchedFusedRMSNormQuantizeQ8_1(
            arena_.d_hidden, arena_.d_attn_out,
            static_cast<const float*>(layer.ffn_norm.data), arena_.d_hidden,
            arena_.d_scratch_q8_act, batch_size, hidden_size, eps,
            arena_.stream);
      }
    } else {
      LaunchBatchedResidualAdd(arena_.d_hidden, arena_.d_attn_out,
                               arena_.d_hidden, batch_size, hidden_size,
                               arena_.stream);

      // FFN RMSNorm (generates BF16 into d_scratch_bf16 directly)
      if (rotation.ffn_in != nullptr) {
        LaunchBatchedRMSNormRotated(
            arena_.d_hidden, static_cast<const float*>(layer.ffn_norm.data),
            arena_.d_normed, arena_.d_scratch_bf16, batch_size, hidden_size,
            eps, rotation.ffn_in, arena_.stream);
      } else {
        LaunchBatchedRMSNorm(arena_.d_hidden,
                             static_cast<const float*>(layer.ffn_norm.data),
                             arena_.d_normed, arena_.d_scratch_bf16, batch_size,
                             hidden_size, eps, arena_.stream);
      }
    }

    // Which buffer holds the Q8_1 form of the SwiGLU output ffn_down consumes.
    // The fused epilogue below moves it out of the shared activation scratch.
    const void* ffn_down_q8_act = arena_.d_scratch_q8_act;
    const void* ffn_down_input = arena_.d_scratch_bf16;

    {
      if (!half_prefill && !ffn_feeds_q8_only) {
        LaunchQuantizeActivationQ8_1(arena_.d_scratch_bf16,
                                     arena_.d_scratch_q8_act, batch_size,
                                     hidden_size, arena_.stream);
      }
      // opt-c192-swiglu-epilogue: when ffn_down also reads the Q8_1 activation,
      // the whole gate -> up -> SwiGLU -> quantize chain collapses into the two
      // projections, because the up projection can apply SwiGLU against the
      // already-written gate and emit the quantized activation from its own
      // accumulator. The FP32 up intermediate is then dead, so its allocation
      // is where the Q8_1 result goes -- reusing it keeps resident memory flat
      // and avoids writing the [batch, k] activation the same kernel is
      // reading.
      // A rotated ffn_down input needs the whole SwiGLU row, which these
      // GEMM epilogues never hold, so rotated layers keep SwiGLU separate.
      const bool rotate_ffn_down = rotation.ffn_down_in != nullptr;
      // An adapted FFN keeps the gate, up and SwiGLU rows in FP32.
      const bool fused_dual_swiglu =
          !lora_ffn_in && !lora_ffn_down && !rotate_ffn_down &&
          reads_q8_act(layer.ffn_gate) && reads_q8_act(layer.ffn_up) &&
          layer.ffn_gate.type == layer.ffn_up.type &&
          reads_q8_act(layer.ffn_down) &&
          IsFusedSwiGluGemmEpilogueSupported(
              layer.ffn_gate.type, batch_size, intermediate_size,
              batch_size * intermediate_size * sizeof(float));
      if (half_prefill && (rotate_ffn_down || lora_ffn_in)) {
        LaunchBatchedQuantGEMMFp16(layer.ffn_gate.type, layer.ffn_gate.data,
                                   arena_.d_scratch_bf16, arena_.d_ffn_gate,
                                   output_rows, intermediate_size, hidden_size,
                                   arena_.stream);
        LaunchBatchedQuantGEMMFp16(layer.ffn_up.type, layer.ffn_up.data,
                                   arena_.d_scratch_bf16, arena_.d_ffn_up,
                                   output_rows, intermediate_size, hidden_size,
                                   arena_.stream);
        {
          const auto* x = static_cast<const __half*>(arena_.d_scratch_bf16);
          const auto rows = static_cast<std::uint32_t>(output_rows);
          const auto first = static_cast<std::uint32_t>(output_first_row);
          lora.After(R::kFfnGate, l, x, hidden_size, arena_.d_ffn_gate,
                     intermediate_size, rows, first);
          lora.After(R::kFfnUp, l, x, hidden_size, arena_.d_ffn_up,
                     intermediate_size, rows, first);
        }
        // The FFN input in d_scratch_bf16 is dead after the up projection
        // and its delta.
        if (rotate_ffn_down)
          LaunchBatchedSwiGLURotateFp16(arena_.d_ffn_gate, arena_.d_ffn_up,
                                        arena_.d_scratch_bf16, output_rows,
                                        intermediate_size, rotation.ffn_down_in,
                                        arena_.stream);
        else
          LaunchBatchedSwiGLUFp16(
              arena_.d_ffn_gate, arena_.d_ffn_up, arena_.d_scratch_bf16,
              output_rows * intermediate_size, arena_.stream);
        ffn_down_input = arena_.d_scratch_bf16;
      } else if (half_prefill) {
        const bool paired = TryLaunchBatchedDualQuantGEMMSwiGLUFp16(
            layer.ffn_gate.type, layer.ffn_up.type, layer.ffn_gate.data,
            layer.ffn_up.data, arena_.d_scratch_bf16, arena_.d_ffn_up,
            output_rows, intermediate_size, hidden_size, arena_.stream);
        if (!paired) {
          LaunchBatchedQuantGEMMFp16(layer.ffn_gate.type, layer.ffn_gate.data,
                                     arena_.d_scratch_bf16, arena_.d_ffn_gate,
                                     output_rows, intermediate_size,
                                     hidden_size, arena_.stream);
          LaunchBatchedQuantGEMMSwiGLUFp16(
              layer.ffn_up.type, layer.ffn_up.data, arena_.d_scratch_bf16,
              arena_.d_ffn_gate, arena_.d_ffn_up, output_rows,
              intermediate_size, hidden_size, arena_.stream);
        }
        ffn_down_input = arena_.d_ffn_up;
      } else if (fused_dual_swiglu) {
        LaunchBatchedDualQuantGEMMSwiGLUQuantizeQ8_1(
            layer.ffn_gate.type, layer.ffn_gate.data, layer.ffn_up.data,
            arena_.d_scratch_q8_act, arena_.d_ffn_gate, arena_.d_ffn_up,
            batch_size, intermediate_size, hidden_size, arena_.stream);
        ffn_down_q8_act = arena_.d_ffn_up;
      } else if (reads_q8_act(layer.ffn_gate) && reads_q8_act(layer.ffn_up) &&
                 layer.ffn_gate.type == layer.ffn_up.type) {
        LaunchBatchedDualQuantGEMMPreQuantized(
            layer.ffn_gate.type, layer.ffn_gate.data, layer.ffn_up.data,
            arena_.d_scratch_q8_act, arena_.d_ffn_gate, arena_.d_ffn_up,
            batch_size, intermediate_size, hidden_size, arena_.stream);
      } else {
        gemm_weight(layer.ffn_gate, arena_.d_scratch_bf16, arena_.d_normed,
                    arena_.d_ffn_gate, intermediate_size, hidden_size,
                    arena_.d_scratch_q8_act);

        gemm_weight(layer.ffn_up, arena_.d_scratch_bf16, arena_.d_normed,
                    arena_.d_ffn_up, intermediate_size, hidden_size,
                    arena_.d_scratch_q8_act);
      }

      if (!half_prefill) {
        lora.After(R::kFfnGate, l, arena_.d_normed, hidden_size,
                   arena_.d_ffn_gate, intermediate_size,
                   static_cast<std::uint32_t>(batch_size));
        lora.After(R::kFfnUp, l, arena_.d_normed, hidden_size, arena_.d_ffn_up,
                   intermediate_size, static_cast<std::uint32_t>(batch_size));
      }

      // opt-c164-swiglu-quant: when ffn_down reads Q8_0 the only consumer of
      // the activation is the quantized buffer, so SwiGLU can write it
      // directly. That drops the FP32 activation and BF16 scratch round trips
      // (about 500 MB per layer at batch 2048) and one kernel launch. Other
      // ffn_down formats still need the FP32/BF16 forms, so they keep the
      // unfused chain.
      if (half_prefill || fused_dual_swiglu) {
        // The up projection's epilogue (or the rotated half SwiGLU above)
        // already wrote the activation.
      } else if (!lora_ffn_down && reads_q8_act(layer.ffn_down) &&
                 rotate_ffn_down) {
        LaunchBatchedFusedSwiGLURotateQuantizeQ8_1(
            arena_.d_ffn_gate, arena_.d_ffn_up, arena_.d_scratch_q8_act,
            batch_size, intermediate_size, rotation.ffn_down_in, arena_.stream);
      } else if (!lora_ffn_down && reads_q8_act(layer.ffn_down)) {
        LaunchBatchedFusedSwiGLUQuantizeQ8_1(
            arena_.d_ffn_gate, arena_.d_ffn_up, arena_.d_scratch_q8_act,
            batch_size, intermediate_size, arena_.stream);
      } else if (rotate_ffn_down) {
        // FP32 SwiGLU, rotated in place, then the same BF16 and Q8_1 forms
        // the unrotated branch below writes.
        LaunchBatchedSwiGLUActivation(
            arena_.d_ffn_gate, arena_.d_ffn_up, arena_.d_ffn_act, nullptr,
            batch_size * intermediate_size, arena_.stream);
        LaunchRotateRowsFp32(arena_.d_ffn_act, rotation.ffn_down_in, batch_size,
                             intermediate_size, arena_.stream);
        LaunchFloatToBfloat16(arena_.d_ffn_act, arena_.d_scratch_bf16,
                              batch_size * intermediate_size, arena_.stream);
        LaunchQuantizeActivationQ8_1(arena_.d_scratch_bf16,
                                     arena_.d_scratch_q8_act, batch_size,
                                     intermediate_size, arena_.stream);
      } else {
        LaunchBatchedSwiGLUActivation(arena_.d_ffn_gate, arena_.d_ffn_up,
                                      arena_.d_ffn_act, arena_.d_scratch_bf16,
                                      batch_size * intermediate_size,
                                      arena_.stream);
        LaunchQuantizeActivationQ8_1(arena_.d_scratch_bf16,
                                     arena_.d_scratch_q8_act, batch_size,
                                     intermediate_size, arena_.stream);
      }
    }

    if (half_prefill) {
      half_writer(layer.ffn_down, ffn_down_input, output_hidden, output_rows,
                  intermediate_size, l, true, R::kFfnDown, output_first_row);
      if (abliteration_residual != nullptr)
        LaunchQwenAbliterateResidualRows(
            output_hidden, model_->AbliterationDirections(),
            abliteration_residual, l, config.num_layers,
            static_cast<std::uint32_t>(output_rows),
            static_cast<std::uint32_t>(hidden_size), arena_.stream);
    } else {
      gemm_weight(layer.ffn_down, ffn_down_input, arena_.d_ffn_act,
                  arena_.d_ffn_out, hidden_size, intermediate_size,
                  ffn_down_q8_act);
      lora.After(R::kFfnDown, l, arena_.d_ffn_act, intermediate_size,
                 arena_.d_ffn_out, hidden_size,
                 static_cast<std::uint32_t>(batch_size));
      project(arena_.d_ffn_out, l, true);
      LaunchBatchedResidualAdd(arena_.d_hidden, arena_.d_ffn_out,
                               arena_.d_hidden, batch_size, hidden_size,
                               arena_.stream);
      // The post-layer residual, before the observer, the feature tap and
      // the next layer's norm read it.
      if (abliteration_residual != nullptr)
        LaunchQwenAbliterateResidualRows(
            arena_.d_hidden, model_->AbliterationDirections(),
            abliteration_residual, l, config.num_layers,
            static_cast<std::uint32_t>(batch_size),
            static_cast<std::uint32_t>(hidden_size), arena_.stream);
    }
    if (activation_observer_) {
      std::vector<float> row(hidden_size);
      HIP_CHECK(hipMemcpyAsync(
          row.data(), arena_.d_hidden + (batch_size - 1) * hidden_size,
          hidden_size * sizeof(float), hipMemcpyDeviceToHost, arena_.stream));
      HIP_CHECK(hipStreamSynchronize(arena_.stream));
      activation_observer_(l, row);
    }

    if (capture_prompt_hidden_) {
      if (const auto tap_index = arena_.GetTargetLayerCaptureIndex(l);
          tap_index.has_value()) {
        float* destination = h_prompt_hidden_.Data() + prompt_capture_offset +
                             (*tap_index * hidden_size);
        HIP_CHECK(hipMemcpy2DAsync(
            destination, target_layer_count * hidden_size * sizeof(float),
            scratch.decode.hidden.data(), hidden_size * sizeof(float),
            hidden_size * sizeof(float), batch_size, hipMemcpyDeviceToHost,
            arena_.stream));
        // Bound the work queued past a tap, as the blocking pageable copy
        // did, so cancelling a prefill stays prompt.
        if (cancellation_check_) {
          HIP_CHECK(hipStreamSynchronize(arena_.stream));
        }
      }
    }
  }

  if (capture_prompt_hidden_) {
    if (target_layer_count == 0) {
      const std::size_t old_size = h_prompt_hidden_.Size();
      const std::size_t chunk_elements = batch_size * hidden_size;
      h_prompt_hidden_.Resize(old_size + chunk_elements);
      HIP_CHECK(hipMemcpyAsync(h_prompt_hidden_.Data() + old_size,
                               scratch.decode.hidden.data(),
                               chunk_elements * sizeof(float),
                               hipMemcpyDeviceToHost, arena_.stream));
    }
    HIP_CHECK(hipStreamSynchronize(arena_.stream));
  }
  last_hidden_offset_ = (batch_size - 1) * hidden_size;

  if (!compute_logits) {
    write.Commit(start_pos + static_cast<std::uint32_t>(batch_size), false);
    return 0;
  }

  // 4-5. Output norm and LM head on the final token
  const float* final_hidden =
      scratch.decode.hidden.data() + ((batch_size - 1) * hidden_size);
  LaunchQwenOutputHead(weights_, final_hidden, scratch.decode.normed.data(),
                       scratch.decode.logits.data(), arena_.stream,
                       arena_.Exl3Scratch());
  QwenHeadLora(lora, weights_, final_hidden, scratch.decode.normed.data(),
               lora_plain_, scratch.decode.logits.data(), config.vocab_size, 1);

  // 6. GPU Argmax. The sampled-token view enters its documented alias epoch
  // only after all SSM layer uses of alpha have completed.
  auto* d_out_token = scratch.decode.sampled_token.data();
  LaunchGPUArgmax(scratch.decode.logits.data(), d_out_token,
                  config.GenerationVocabSize(), arena_.stream);

  std::uint32_t next_token_id = 0;
  HIP_CHECK(hipMemcpyAsync(&next_token_id, d_out_token, sizeof(std::uint32_t),
                           hipMemcpyDeviceToHost, arena_.stream));
  HIP_CHECK(hipStreamSynchronize(arena_.stream));

  const auto result =
      CheckedSampleToken(next_token_id, config.GenerationVocabSize());
  write.Commit(start_pos + static_cast<std::uint32_t>(batch_size), true);
  return result;
}

std::vector<tokenization::TokenId> QwenGpuExecutor::ForwardVerificationChunk(
    std::span<const tokenization::TokenId> candidate_tokens,
    std::uint32_t start_pos, bool capture_logits) {
  return ForwardDecodeEquivalentVerificationChunk(candidate_tokens, start_pos,
                                                  capture_logits);
}

void QwenGpuExecutor::CommitVerificationChunk(
    std::span<const tokenization::TokenId> committed_tokens,
    std::uint32_t start_pos) {
  if (committed_tokens.empty()) {
    return;
  }
  CheckReset();
  if (start_pos > arena_.GetMaxContext() ||
      committed_tokens.size() > arena_.GetMaxContext() - start_pos)
    throw std::length_error("committed Qwen chunk exceeds context");
  models::qwen::ContinuationWrite write(
      continuation_hooks_, start_pos,
      start_pos + static_cast<std::uint32_t>(committed_tokens.size()));
  std::size_t replayed = 0;
  if (replaying_ssm_state_) {
    while (replayed < committed_tokens.size() &&
           arena_.CanReplaySsmPosition(start_pos +
                                       static_cast<std::uint32_t>(replayed)))
      ++replayed;
    std::size_t first = 0;
    for (std::size_t row = 0; row < replayed; ++row) {
      if (row + 1 == replayed ||
          (arena_.GetRecurrentStateStorage() ==
               QwenRecurrentStateStorage::kFp16 &&
           arena_.replay_ends_[(start_pos + row) % arena_.replay_rows_])) {
        ReplaySsmState(start_pos + static_cast<std::uint32_t>(first),
                       static_cast<std::uint32_t>(row + 1 - first));
        first = row + 1;
      }
    }
  }
  replaying_ssm_state_ = false;
  if (replayed == committed_tokens.size()) {
    write.Commit(
        start_pos + static_cast<std::uint32_t>(committed_tokens.size()), false);
    return;
  }
  arena_.DisableSsmReplayCapture();

  const bool capture_hidden = capture_prompt_hidden_;
  capture_prompt_hidden_ = false;
  try {
    // Unrecorded rows must use the original decode arithmetic. Prefill
    // projections can round differently and leave a different recurrent state.
    for (std::size_t row = replayed; row < committed_tokens.size(); ++row)
      (void)ForwardToken(committed_tokens[row],
                         start_pos + static_cast<std::uint32_t>(row), false);
  } catch (...) {
    capture_prompt_hidden_ = capture_hidden;
    throw;
  }
  capture_prompt_hidden_ = capture_hidden;
  write.Commit(start_pos + static_cast<std::uint32_t>(committed_tokens.size()),
               false);
}

}  // namespace gufo::hip
#endif  // defined(ENGINE_ENABLE_HIP)
