#if defined(ENGINE_ENABLE_HIP)
#include <algorithm>
#include <cstdlib>
#include <stdexcept>

#include "src/core/hip/hip_utils.hpp"
#include "src/kernels/rocm/gemm/prefill_fp16.hpp"
#include "src/models/qwen/gemm_route.hpp"
#include "src/models/qwen/hip/detail/attention_policy.hpp"
#include "src/models/qwen/hip/detail/decode_step.hpp"
#include "src/models/qwen/hip/detail/telemetry.hpp"
#include "src/models/qwen/hip/executor.hpp"
#include "src/models/qwen/hip/lora.hpp"
#include "src/models/qwen/hip/ops.hpp"
#include "src/models/qwen/hip/ops/abliteration.hpp"
#include "src/models/qwen/hip/ops/hadamard.hpp"
#include "src/models/qwen/hip/output_head.hpp"
#include "src/models/qwen/hip/projection_rows.hpp"
#include "src/models/qwen/prompt_plan.hpp"

namespace gufo::hip {
namespace {
bool HalfPromptWeights(const models::QwenModelWeights& weights) {
  const auto& config = weights.config;
  // Large Qwen27B low-bit prefill is qualified independently from the Q8
  // target and from the small-batch decode/verification kernels.
  if (config.hidden_size != 5120 || config.intermediate_size != 17408 ||
      config.num_layers != 64 || config.AttentionSize() != 6144 ||
      config.ssm_inner_size != 6144)
    return false;
  bool low_bit_ffn = false;
  for (const auto& layer : weights.layers) {
    using namespace models::qwen;
    for (unsigned id = 0; id < text_matrices.size(); ++id) {
      const bool used = layer.is_full_attention
                            ? (id <= Wv || id == Wo || id >= Wg)
                            : (id >= Wqkv && id != Wo);
      if (!used)
        continue;
      const auto& tensor = layer.*text_matrices[id];
      if (!PromptQuant(tensor))
        return false;
      low_bit_ffn |= id >= Wg && detail::IsNativeWmmaQuant(tensor.type);
    }
  }
  return low_bit_ffn;
}
using namespace models::qwen;
using namespace core::plan;
struct PromptCall {
  QwenGpuArena& a;
  const models::QwenModelWeights& weights;
  const QwenTerms lora;
  models::qwen::vision::DeviceInput& image;
  const QwenAbliterationPlan& directions;
  const float* settings;
  const float* residual_settings;
  unsigned pos, rows;
  QwenRecurrentStateIo recurrent_state;
  KvarnPassPlan kp;
  KvarnPrefillPlan kw;
  QwenFfnScratch workspace;
  PromptRules rules;
  const ModelConfig& c = weights.config;
  const unsigned h = c.hidden_size, m = c.intermediate_size;
  hipStream_t stream = a.stream;
  const std::size_t total_k = a.GetAttentionKvPlaneElements();
  unsigned l{}, first{};
  unsigned out_rows() const { return rows - first; }
  float* hidden() const { return a.d_hidden + std::size_t(first) * h; }
  auto& w() const { return weights.layers[l]; }
  unsigned attn_layer() const { return l / c.full_attention_interval; }
  struct View {
    const models::QwenTensorRef& weight;
    float* x;
    const void* packed;
    const void* q8;
    float* y;
    float* residual;
    unsigned n, first;
  };
  View view(const BoundLaunch& op) const {
    auto r = static_cast<TextMatrix>(op.shape.range);
    const auto role = r == WdPacked ? Wd : r;
    const unsigned offset = (role == Wo || role >= Wg) ? first : 0;
    const bool mixer = role == Wo || role == Ws;
    float* outputs[] = {a.d_ssm_qkv,  a.d_k,         a.d_v,        a.d_ssm_qkv,
                        a.d_ssm_gate, a.d_alpha_buf, a.d_beta_buf, a.d_attn_out,
                        a.d_attn_out, a.d_ffn_gate,  a.d_ffn_up,   a.d_ffn_out};
    auto* x = mixer        ? a.d_ssm_out + std::size_t{offset} * op.shape.inner
              : role == Wd ? a.d_ffn_act
                           : a.d_normed;
    void* packed =
        r == WdPacked ? static_cast<void*>(a.d_ffn_up) : a.d_scratch_bf16;
    void* quant =
        r == WdPacked ? static_cast<void*>(a.d_ffn_up) : a.d_scratch_q8_act;
    return {w().*text_matrices[role],
            x,
            packed,
            quant,
            outputs[role],
            a.d_hidden + std::size_t{offset} * h,
            rows - offset,
            offset};
  }
  float* last() const { return a.d_hidden + std::size_t(rows - 1) * h; }
  void half_gemm(const BoundLaunch& op) {
    const auto v = view(op);
    LaunchBatchedQuantGEMMFp16(v.weight.type, v.weight.data, v.packed, v.y, v.n,
                               op.shape.cols, op.shape.inner, stream);
  }
  void half_residual(const BoundLaunch& op) {
    const auto v = view(op);
    LaunchBatchedQuantGEMMResidualFp16(v.weight.type, v.weight.data, v.packed,
                                       v.residual, v.n, op.shape.cols,
                                       op.shape.inner, stream);
  }
  template<auto Method>
  void projection(const BoundLaunch& op) {
    const auto v = view(op);
    QwenProjectionRows projection{
        v.weight,       v.x, v.y, v.n, op.shape.cols, op.shape.inner, stream,
        a.Exl3Scratch()};
    (projection.*Method)();
  }
  void f32_gemm(const BoundLaunch& op) {
    const auto v = view(op);
    LaunchHipblasGEMM(a.hipblas_handle, v.weight.data, false, v.x, v.y, v.n,
                      op.shape.cols, op.shape.inner, a.d_scratch_bf16, stream);
  }
  void q8_gemm(const BoundLaunch& op) {
    const auto v = view(op);
    LaunchBatchedQuantGEMMPreQuantized(v.weight.type, v.weight.data, v.q8, v.y,
                                       v.n, op.shape.cols, op.shape.inner,
                                       stream);
  }
  void quant_gemm(const BoundLaunch& op) {
    const auto v = view(op);
    LaunchBatchedQuantGEMM(v.weight.type, v.weight.data, v.packed, v.y, v.n,
                           op.shape.cols, op.shape.inner, stream);
  }
  void dequant(const BoundLaunch& op) {
    const auto v = view(op);
    LaunchDequantizeToBf16(v.weight.type, v.weight.data, a.d_weights_bf16,
                           std::size_t(op.shape.cols) * op.shape.inner, stream);
  }
  void blas_gemm(const BoundLaunch& op) {
    const auto v = view(op);
    LaunchHipblasGEMMBF16(a.hipblas_handle, a.d_weights_bf16, v.packed, v.y,
                          v.n, op.shape.cols, op.shape.inner, stream);
  }
  void lt_gemm(const BoundLaunch& op) {
    const auto v = view(op);
    a.hipblaslt_gemm->RunBf16OrBlas(a.hipblas_handle, a.d_weights_bf16,
                                    v.packed, v.y, v.n, op.shape.cols,
                                    op.shape.inner, stream);
  }
  void writer_terms(const BoundLaunch& op) {
    const auto v = view(op);
    lora.Run(op.shape.range >= Wd ? QwenSite::kDown : QwenSite::kWriter, l, v.x,
             op.shape.inner, {{v.y, h}}, v.n, v.first);
  }
  void half_writer_terms(const BoundLaunch& op) {
    const auto v = view(op);
    lora.Run(op.shape.range >= Wd ? QwenSite::kDown : QwenSite::kWriter, l,
             static_cast<const __half*>(v.packed), op.shape.inner,
             {{settings ? v.y : v.residual, h}}, v.n, v.first);
  }
  void writer_direction(const BoundLaunch& op) {
    const auto v = view(op);
    directions.Run(v.y, settings, l,
                   op.shape.range >= Wd ? adapt::AbliterationPoint::kMlp
                                        : adapt::AbliterationPoint::kAttention,
                   v.n, stream);
  }
  void residual(const BoundLaunch& op) {
    const auto v = view(op);
    LaunchBatchedResidualAdd(v.residual, v.y, v.residual, v.n, h, stream);
  }
  enum class NormFormat { Bfloat, Half, Quant };
  template<NormFormat format, bool rotated>
  void norm(const BoundLaunch& op) {
    const bool ff = op.shape.range;
    const auto* x = ff ? hidden() : a.d_hidden;
    const auto n = ff ? out_rows() : rows;
    const auto* weight =
        static_cast<const float*>(ff ? w().ffn_norm.data : w().attn_norm.data);
    const auto* signs = ff ? w().rotation.ffn_in : w().rotation.attn_in;
    if constexpr (format == NormFormat::Quant) {
      const auto* residual = ff ? a.d_attn_out : nullptr;
      auto* sum = ff ? a.d_hidden : nullptr;
      if constexpr (rotated)
        LaunchBatchedFusedRMSNormRotateQuantizeQ8_1(x, residual, weight, sum,
                                                    a.d_scratch_q8_act, n, h,
                                                    1e-6F, signs, stream);
      else
        LaunchBatchedFusedRMSNormQuantizeQ8_1(
            x, residual, weight, sum, a.d_scratch_q8_act, n, h, 1e-6F, stream);
    } else if constexpr (format == NormFormat::Half) {
      if constexpr (rotated)
        LaunchBatchedRMSNormRotatedFp16(x, weight, a.d_scratch_bf16, n, h,
                                        1e-6F, signs, stream);
      else
        LaunchBatchedRMSNormFp16(x, nullptr, weight, nullptr, a.d_scratch_bf16,
                                 n, h, 1e-6F, stream);
    } else if constexpr (rotated)
      LaunchBatchedRMSNormRotated(x, weight, a.d_normed, a.d_scratch_bf16, n, h,
                                  1e-6F, signs, stream);
    else
      LaunchBatchedRMSNorm(x, weight, a.d_normed, a.d_scratch_bf16, n, h, 1e-6F,
                           stream);
  }
  void batch_embed() {
    LaunchBatchedEmbeddingLookup(weights.token_embd.data,
                                 weights.token_embd.type, a.d_prompt_tokens,
                                 a.d_hidden, rows, h, stream);
  }
  void unpack() {
    LaunchBatchedUnpackQG(a.d_ssm_qkv, a.d_q, a.d_ssm_gate, rows,
                          c.num_attention_heads, c.head_dim, stream);
  }
  void qk_store() {
    LaunchBatchedFusedQKNormRoPEKvWrite(
        a.d_q, a.d_k, a.d_v, static_cast<const float*>(w().attn_q_norm.data),
        static_cast<const float*>(w().attn_k_norm.data), a.d_q, a.d_k,
        a.d_kv_cache, OffsetIfPresent(a.d_kv_cache, total_k),
        a.d_attention_kv_f16,
        OffsetIfPresent(static_cast<std::uint16_t*>(a.d_attention_kv_f16),
                        total_k),
        a.GetKvBlockTable(), attn_layer(), pos, rows, a.GetMaxContext(),
        c.num_attention_heads, c.num_key_value_heads, c.head_dim, c.rotary_dim,
        c.rope_theta, 1e-6F, stream, image.rope());
  }
  void q_norm() {
    LaunchBatchedPerHeadRMSNorm(
        a.d_q, static_cast<const float*>(w().attn_q_norm.data), a.d_q, rows,
        c.num_attention_heads, c.head_dim, 1e-6F, stream);
  }
  void k_norm() {
    LaunchBatchedPerHeadRMSNorm(
        a.d_k, static_cast<const float*>(w().attn_k_norm.data), a.d_k, rows,
        c.num_key_value_heads, c.head_dim, 1e-6F, stream);
  }
  void rope() {
    LaunchBatchedRoPE(a.d_q, a.d_k, rows, c.num_attention_heads,
                      c.num_key_value_heads, c.head_dim, c.rotary_dim, pos,
                      c.rope_theta, stream, image.rope());
  }
  void kvarn_pass() {
    LaunchKvarnPassAttention(a.d_q, a.d_k, a.d_v, a.d_ssm_gate,
                             a.GetKvarnView(), a.d_ssm_out, attn_layer(), pos,
                             rows, kp, a.GetKvarnScratch(), stream);
  }
  void kvarn_prefill() {
    LaunchKvarnPrefillAttention(
        a.d_q, a.d_k, a.d_v, a.d_ssm_gate, a.GetKvarnView(), a.d_ssm_out,
        attn_layer(), pos, static_cast<std::uint32_t>(rows), kw, workspace.gate,
        workspace.up, a.GetKvarnStaging(), first, stream);
  }
  void wmma() {
    if (!LaunchQwenWmmaAttention(
            a.d_q, a.d_k, a.d_v, a.d_ssm_gate, a.d_kv_cache,
            OffsetIfPresent(a.d_kv_cache, total_k), a.d_attention_kv_f16,
            OffsetIfPresent(static_cast<std::uint16_t*>(a.d_attention_kv_f16),
                            total_k),
            a.GetKvBlockTable(), a.d_ssm_out, attn_layer(), pos, rows,
            a.GetMaxContext(), c.num_attention_heads, c.num_key_value_heads,
            c.head_dim, stream,
            /*lse_out=*/nullptr, /*key_begin=*/0,
            /*skip_kv_write=*/rules.fused_qk, workspace.gate, workspace.up,
            first))
      throw std::logic_error("bound wmma shape rejected");
    detail::EmitAttentionDispatch("prefill_wmma", "");
  }
  void attention() {
    LaunchBatchedAttention(
        a.d_q, a.d_k, a.d_v, a.d_ssm_gate, a.d_kv_cache,
        OffsetIfPresent(a.d_kv_cache, total_k), a.d_attention_kv_f16,
        OffsetIfPresent(static_cast<std::uint16_t*>(a.d_attention_kv_f16),
                        total_k),
        a.GetKvBlockTable(), a.d_ssm_out, attn_layer(), pos, rows,
        a.GetMaxContext(), c.num_attention_heads, c.num_key_value_heads,
        c.head_dim, stream, rules.fused_qk);
    if (detail::DispatchTelemetryEnabled()) {
      const auto context = std::size_t{pos} + rows;
      if (!detail::BatchedAttentionScoresFitLds(context))
        detail::EmitAttentionDispatch(
            a.d_kv_cache ? "prefill_online_fp32" : "prefill_online_fp16",
            "prefill_baseline: score_rows_exceed_lds");
      else
        detail::EmitAttentionDispatch(
            "prefill_baseline", detail::ShouldAttemptOptimizedAttention(context)
                                    ? "prefill_tiled: rejected"
                                    : "prefill_tiled: below_threshold");
    }
  }
  void capture_ssm() {
    if (a.IsSsmReplayCaptureActive())
      LaunchCaptureBatchedSsmReplay(a.d_ssm_qkv, a.d_alpha_buf, a.d_beta_buf,
                                    a.GetSsmReplayCapture(), c.SsmLayerIndex(l),
                                    pos, rows, c.SsmQkvSize(),
                                    c.ssm_time_step_rank, stream);
  }
  void row_split(const BoundLaunch& op) {
    LaunchBatchedSSMConvRecurrenceRowSplit(
        a.d_ssm_qkv, static_cast<const float*>(w().ssm_conv1d.data),
        recurrent_state, a.d_conv_out, a.d_alpha_buf, a.d_beta_buf,
        static_cast<const float*>(w().ssm_a.data),
        static_cast<const float*>(w().ssm_dt.data),
        static_cast<const float*>(w().ssm_norm.data), a.d_ssm_gate, a.d_ssm_out,
        (op.shape.range & 1) ? a.d_scratch_q8_act : nullptr, a.d_ssm_kq_scales,
        a.d_ssm_alpha_beta, c.SsmLayerIndex(l), rows, c.SsmQkvSize(),
        c.ssm_group_count, c.ssm_time_step_rank, c.ssm_state_size,
        c.SsmValueSize(), stream, a.GetRecurrentStateStorage(),
        (op.shape.range & 2) ? a.d_scratch_bf16 : nullptr,
        w().rotation.ssm_out_in);
  }
  void recur() {
    LaunchBatchedSSMConvRecurrence(
        a.d_ssm_qkv, static_cast<const float*>(w().ssm_conv1d.data),
        recurrent_state, a.d_conv_out, a.d_alpha_buf, a.d_beta_buf,
        static_cast<const float*>(w().ssm_a.data),
        static_cast<const float*>(w().ssm_dt.data),
        static_cast<const float*>(w().ssm_norm.data), a.d_ssm_gate, a.d_ssm_out,
        c.SsmLayerIndex(l), rows, c.SsmQkvSize(), c.ssm_group_count,
        c.ssm_time_step_rank, c.ssm_state_size, c.SsmValueSize(), stream,
        a.GetRecurrentStateStorage());
  }
  void half_rotate_swiglu() {
    LaunchBatchedSwiGLURotateFp16(a.d_ffn_gate, a.d_ffn_up, a.d_scratch_bf16,
                                  out_rows(), m, w().rotation.ffn_down_in,
                                  stream);
  }
  void half_swiglu() {
    LaunchBatchedSwiGLUFp16(a.d_ffn_gate, a.d_ffn_up, a.d_scratch_bf16,
                            std::size_t{out_rows()} * m, stream);
  }
  void half_pair() {
    if (!TryLaunchBatchedDualQuantGEMMSwiGLUFp16(
            w().ffn_gate.type, w().ffn_up.type, w().ffn_gate.data,
            w().ffn_up.data, a.d_scratch_bf16, a.d_ffn_up, out_rows(), m, h,
            stream))
      throw std::logic_error("bound half_pair shape rejected");
  }
  void half_up_swiglu() {
    LaunchBatchedQuantGEMMSwiGLUFp16(w().ffn_up.type, w().ffn_up.data,
                                     a.d_scratch_bf16, a.d_ffn_gate, a.d_ffn_up,
                                     out_rows(), m, h, stream);
  }
  void pair_q8_swiglu() {
    LaunchBatchedDualQuantGEMMSwiGLUQuantizeQ8_1(
        w().ffn_gate.type, w().ffn_gate.data, w().ffn_up.data,
        a.d_scratch_q8_act, a.d_ffn_gate, a.d_ffn_up, rows, m, h, stream);
  }
  void pair_q8() {
    LaunchBatchedDualQuantGEMMPreQuantized(
        w().ffn_gate.type, w().ffn_gate.data, w().ffn_up.data,
        a.d_scratch_q8_act, a.d_ffn_gate, a.d_ffn_up, rows, m, h, stream);
  }
  void rotate_q8_swiglu() {
    LaunchBatchedFusedSwiGLURotateQuantizeQ8_1(
        a.d_ffn_gate, a.d_ffn_up, a.d_scratch_q8_act, rows, m,
        w().rotation.ffn_down_in, stream);
  }
  void q8_swiglu() {
    LaunchBatchedFusedSwiGLUQuantizeQ8_1(a.d_ffn_gate, a.d_ffn_up,
                                         a.d_scratch_q8_act, rows, m, stream);
  }
  void plain_swiglu() {
    LaunchBatchedSwiGLUActivation(a.d_ffn_gate, a.d_ffn_up, a.d_ffn_act,
                                  nullptr, std::size_t{rows} * m, stream);
  }
  void bf16_swiglu() {
    LaunchBatchedSwiGLUActivation(a.d_ffn_gate, a.d_ffn_up, a.d_ffn_act,
                                  a.d_scratch_bf16, std::size_t{rows} * m,
                                  stream);
  }
  void rotate_down() {
    LaunchRotateRowsFp32(a.d_ffn_act, w().rotation.ffn_down_in, rows, m,
                         stream);
  }
  void bf16_down() {
    LaunchFloatToBfloat16(a.d_ffn_act, a.d_scratch_bf16, std::size_t{rows} * m,
                          stream);
  }
  void image_rows() { image.Inject(a.d_hidden, pos, rows, h, 1, stream); }
  void quantize(const BoundLaunch& op) {
    LaunchQuantizeActivationQ8_1(a.d_scratch_bf16, a.d_scratch_q8_act, rows,
                                 op.shape.cols, stream);
  }
  template<auto Convert>
  void convert_context(const BoundLaunch& op) {
    const auto v = view(op);
    Convert(v.x, a.d_scratch_bf16, std::size_t{v.n} * op.shape.inner, stream);
  }
  void rotate_writer(const BoundLaunch& op) {
    const auto v = view(op);
    LaunchRotateRowsFp32(v.x,
                         op.shape.range == Wo ? w().rotation.attn_out_in
                                              : w().rotation.ssm_out_in,
                         v.n, op.shape.inner, stream);
  }
  void q8_context(const BoundLaunch& op) {
    const auto v = view(op);
    LaunchQuantizeActivationQ8_1FromFp32(v.x, a.d_scratch_q8_act, v.n,
                                         op.shape.inner, stream);
  }
  template<bool Half>
  auto input() const {
    if constexpr (Half)
      return static_cast<const __half*>(a.d_scratch_bf16);
    else
      return a.d_normed;
  }
  template<bool Half>
  void gate_terms() {
    lora.Run(QwenSite::kGateUp, l, input<Half>(), h,
             {{a.d_ffn_gate, m}, {a.d_ffn_up, m}}, out_rows(), first);
  }
  template<bool Half>
  void qkv_terms() {
    const auto kv = c.num_key_value_heads * c.head_dim;
    lora.Run(QwenSite::kInputs, l, input<Half>(), h,
             {{a.d_ssm_qkv, 2 * c.AttentionSize()}, {a.d_k, kv}, {a.d_v, kv}},
             rows);
  }
  template<bool Half>
  void ssm_terms() {
    lora.Run(QwenSite::kInputs, l, input<Half>(), h,
             {{a.d_ssm_qkv, c.SsmQkvSize()},
              {a.d_ssm_gate, c.ssm_inner_size},
              {a.d_alpha_buf, c.ssm_time_step_rank},
              {a.d_beta_buf, c.ssm_time_step_rank}},
             rows);
  }
  void residual_direction() {
    directions.Run(hidden(), residual_settings, l,
                   adapt::AbliterationPoint::kResidual, out_rows(), stream);
  }
  template<auto Method>
  static constexpr auto family = FamilyKernel<PromptCall, Method>;
  static KernelTable Kernels() {
    using F = PromptCall;
    return {
        {"half_gemm", family<&F::half_gemm>},
        {"half_residual", family<&F::half_residual>},
        {"bf16_gemm", family<&F::projection<&QwenProjectionRows::Bf16>>},
        {"f32_gemm", family<&F::f32_gemm>},
        {"q8_gemm", family<&F::q8_gemm>},
        {"quant_gemm", family<&F::quant_gemm>},
        {"dequant", family<&F::dequant>},
        {"blas_gemm", family<&F::blas_gemm>},
        {"lt_gemm", family<&F::lt_gemm>},
        {"exl3",
         family<&F::projection<&QwenProjectionRows::Exl3<Exl3Pass::kPrefill>>>},
        {"writer_terms", family<&F::writer_terms>},
        {"half_writer_terms", family<&F::half_writer_terms>},
        {"writer_direction", family<&F::writer_direction>},
        {"residual", family<&F::residual>},
        {"norm", family<&F::norm<NormFormat::Bfloat, false>>},
        {"rot_norm", family<&F::norm<NormFormat::Bfloat, true>>},
        {"half_norm", family<&F::norm<NormFormat::Half, false>>},
        {"half_rot_norm", family<&F::norm<NormFormat::Half, true>>},
        {"q8_norm", family<&F::norm<NormFormat::Quant, false>>},
        {"q8_rot_norm", family<&F::norm<NormFormat::Quant, true>>},
        {"batch_embed", family<&F::batch_embed>},
        {"unpack", family<&F::unpack>},
        {"qk_store", family<&F::qk_store>},
        {"q_norm", family<&F::q_norm>},
        {"k_norm", family<&F::k_norm>},
        {"rope", family<&F::rope>},
        {"kvarn_pass", family<&F::kvarn_pass>},
        {"kvarn_prefill", family<&F::kvarn_prefill>},
        {"wmma", family<&F::wmma>},
        {"attention", family<&F::attention>},
        {"capture_ssm", family<&F::capture_ssm>},
        {"row_split", family<&F::row_split>},
        {"recur", family<&F::recur>},
        {"half_rotate_swiglu", family<&F::half_rotate_swiglu>},
        {"half_swiglu", family<&F::half_swiglu>},
        {"half_pair", family<&F::half_pair>},
        {"half_up_swiglu", family<&F::half_up_swiglu>},
        {"pair_q8_swiglu", family<&F::pair_q8_swiglu>},
        {"pair_q8", family<&F::pair_q8>},
        {"rotate_q8_swiglu", family<&F::rotate_q8_swiglu>},
        {"q8_swiglu", family<&F::q8_swiglu>},
        {"plain_swiglu", family<&F::plain_swiglu>},
        {"bf16_swiglu", family<&F::bf16_swiglu>},
        {"rotate_down", family<&F::rotate_down>},
        {"bf16_down", family<&F::bf16_down>},
        {"image", family<&F::image_rows>},
        {"quantize", family<&F::quantize>},
        {"rotate_writer", family<&F::rotate_writer>},
        {"half_context", family<&F::convert_context<LaunchFloatToFp16>>},
        {"q8_context", family<&F::q8_context>},
        {"bf16_context", family<&F::convert_context<LaunchFloatToBfloat16>>},
        {"half_gate_terms", family<&F::gate_terms<true>>},
        {"gate_terms", family<&F::gate_terms<false>>},
        {"half_qkv_terms", family<&F::qkv_terms<true>>},
        {"qkv_terms", family<&F::qkv_terms<false>>},
        {"half_ssm_terms", family<&F::ssm_terms<true>>},
        {"ssm_terms", family<&F::ssm_terms<false>>},
        {"residual_direction", family<&F::residual_direction>}};
  }
};
}  // namespace

struct QwenPassPrograms::Prompt {
  using Cache = PlanCache<unsigned>;
  struct Layer {
    QwenLayerRouteResolution telemetry;
    std::unique_ptr<Cache> mixer, ffn;
  };
  std::vector<Layer> layers;
  TextProgram start, end;
  bool half{};
  PromptRules rules;
};
bool QwenGpuExecutor::UsesFp16Prefill(std::size_t batch) const {
  return batch >= 1024 && programs_->prompt->half;
}
void QwenGpuExecutor::BindPromptPlans(QwenPassPrograms& result) const {
  auto p = std::make_shared<QwenPassPrograms::Prompt>();
  p->half = HalfPromptWeights(weights_);
  auto& r = p->rules;
  const auto& c = weights_.config;
  r.kvarn = arena_.UsesKvarn();
  r.directions = model_->Abliteration() != nullptr;
  r.fused_qk = ResolveQwenLayerRoute(policy_, QwenExecutionMode::kPrefill, true)
                   .fuse_qk_norm_rope_kv &&
               detail::IsFusedQkNormSupported(c.head_dim);
  const bool f16 = arena_.d_attention_kv_f16 != nullptr;
  r.wmma = detail::IsTiledAttentionSupported(
      {1, 0, arena_.GetMaxContext(), c.num_attention_heads,
       c.num_key_value_heads, c.head_dim, f16, f16});
  r.split_ssm = detail::ShouldUseSsmRowSplitRecurrence(
      IsDeltaNetRowSplitSupported(c.ssm_state_size, c.SsmValueSize()),
      arena_.d_ssm_kq_scales && arena_.d_ssm_alpha_beta);
  r.epilogue_q8 = IsFusedSSMEpilogueQuantizeQ8_1Supported(c.SsmValueSize(),
                                                          c.ssm_inner_size);
  r.norm_q8 = IsFusedRMSNormQuantizeQ8_1Supported(c.hidden_size);
  r.blas_lt = arena_.hipblaslt_gemm != nullptr;
  auto kernels = PromptCall::Kernels();
  p->start = BuildPlan(TextEmbedding(true), kernels);
  p->end = QwenOutputRow::Bind(weights_, true, true, model_->Terms().HasHead());
  for (unsigned l = 0; l < c.num_layers; ++l) {
    const auto& w = weights_.layers[l];
    auto terms = [&](QwenSite site) {
      return model_->Terms().Has(l + 1, site);
    };
    auto make = [&](unsigned mask, auto builder) {
      return std::make_unique<QwenPassPrograms::Prompt::Cache>(
          mask,
          [&](unsigned key) {
            if (key & Half)
              key &= ~(Multi | Dual);
            else
              key &= ~Direction;
            return key;
          },
          [&](unsigned key) {
            return BuildPlan(builder(c, w, l, key, r), kernels);
          });
    };
    const bool dequant = std::ranges::any_of(text_matrices, [&](auto member) {
      return (w.*member).type == core::GgmlType::kQ8_K;
    });
    unsigned common = (dequant ? Multi : 0u) | (p->half ? Half : 0u) |
                      (p->half && r.directions ? Direction : 0u);
    auto& layer = p->layers.emplace_back();
    layer.telemetry = ResolveQwenLayerRouteWithReasons(
        policy_, QwenExecutionMode::kPrefill, w.is_full_attention);
    layer.mixer =
        make(common | (r.kvarn && w.is_full_attention ? KvarnShort : 0u) |
                 (terms(QwenSite::kInputs) ? InputTerms : 0u) |
                 (terms(QwenSite::kWriter) ? WriterTerms : 0u),
             PromptMixer);
    layer.ffn =
        make(common | (w.ffn_gate.type == core::GgmlType::kQ8_0 ? Dual : 0u) |
                 (terms(QwenSite::kGateUp) ? GateTerms : 0u) |
                 (terms(QwenSite::kDown) ? DownTerms : 0u),
             PromptFfn);
  }
  result.prompt = std::move(p);
}
tokenization::TokenId QwenGpuExecutor::ForwardPromptChunk(
    std::span<const tokenization::TokenId> prompt_tokens,
    std::uint32_t start_pos, bool compute_logits) {
  CheckReset();
  const auto& config = weights_.config;
  const std::size_t hidden_size = config.hidden_size;
  const std::size_t batch_size = prompt_tokens.size();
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
      programs_->prompt->rules.kvarn &&
      UseKvarnPrefillPass(kvarn_rows, KvarnPrefillHeadsPerGroup(
                                          start_pos + kvarn_rows,
                                          attention_workspace.gate.size_bytes(),
                                          attention_workspace.up.size_bytes()));
  QwenCarry carry{arena_, start_pos, kvarn_rows};
  ExecutePlan(programs_->carry[!kvarn_pass], &carry);
  const std::size_t target_layer_count = arena_.GetTargetLayerCapture().size();
  const std::size_t prompt_capture_offset = h_prompt_hidden_.Size();
  if (capture_prompt_hidden_ && target_layer_count > 0) {
    h_prompt_hidden_.Resize(prompt_capture_offset +
                            batch_size * target_layer_count * hidden_size);
  }

  // 1. Copy prompt token IDs to GPU
  HIP_CHECK(hipMemcpyAsync(scratch.decode.prompt_tokens.data(),
                           prompt_tokens.data(),
                           batch_size * sizeof(std::uint32_t),
                           hipMemcpyHostToDevice, arena_.stream));

  const auto& programs = *programs_->prompt;
  PromptCall frame{arena_,
                   weights_,
                   LoraPass(),
                   vision_input_,
                   model_->RowTerms(),
                   AbliterationDeviceSettings(),
                   AbliterationResidualDeviceSettings(),
                   start_pos,
                   static_cast<unsigned>(batch_size),
                   arena_.BeginRecurrentWrite(),
                   carry.pass,
                   carry.prefill,
                   attention_workspace,
                   programs.rules};
  auto run = [&](const TextProgram& program) {
    if (!ExecutePlan(program, &frame))
      throw std::runtime_error("prompt launch failed");
  };
  run(programs.start);
  const bool half = UsesFp16Prefill(batch_size);
  const unsigned shape =
      (batch_size > 1 ? Multi : 0u) | (half ? Half : 0u) |
      (kvarn_pass ? KvarnShort : 0u) | (frame.settings ? Direction : 0u) |
      (IsFusedSwiGluGemmEpilogueSupported(
           core::GgmlType::kQ8_0, batch_size, config.intermediate_size,
           batch_size * config.intermediate_size * sizeof(float))
           ? Dual
           : 0u);
  for (unsigned l = 0; l < config.num_layers; ++l) {
    PrefillLayerCheckpoint(l);
    frame.l = l;
    frame.first =
        half && l + 1 == config.num_layers &&
                (!capture_prompt_hidden_ ||
                 (target_layer_count && !arena_.GetTargetLayerCaptureIndex(l)))
            ? ((batch_size - 1) / 256) * 256
            : 0;
    auto active = [&](QwenSite site, unsigned flag) {
      return frame.lora.Group(site, l).empty() ? 0u : flag;
    };
    const auto& layer = programs.layers[l];
    const auto& route = layer.telemetry;
    detail::EmitQwenRouteResolution(
        "prefill", l, route.plan.full_attention ? "attention" : "ssm",
        route.plan.Fingerprint(), static_cast<unsigned>(route.rejected));
    run((*layer.mixer)[shape | active(QwenSite::kInputs, InputTerms) |
                       active(QwenSite::kWriter, WriterTerms)]
            .launches);
    run((*layer.ffn)[shape | active(QwenSite::kGateUp, GateTerms) |
                     active(QwenSite::kDown, DownTerms)]
            .launches);
    if (activation_observer_) {
      auto& row = observer_row_;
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
  QwenOutputRow{
      weights_,        frame.last(),  arena_.d_normed,
      arena_.d_logits, arena_.stream, arena_.Exl3Scratch(),
      &frame.lora,     lora_plain_,   scratch.decode.sampled_token.data()}
      .Run(programs.end);
  auto* d_out_token = scratch.decode.sampled_token.data();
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
