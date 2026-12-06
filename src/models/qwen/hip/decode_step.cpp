#if defined(ENGINE_ENABLE_HIP)
#include "src/models/qwen/hip/detail/decode_step.hpp"

#include "src/core/hip/hip_utils.hpp"
#include "src/models/qwen/hip/detail/attention_policy.hpp"
#include "src/models/qwen/hip/detail/telemetry.hpp"
#include "src/models/qwen/hip/executor.hpp"
#include "src/models/qwen/hip/lora.hpp"
#include "src/models/qwen/hip/ops.hpp"
#include "src/models/qwen/hip/ops/abliteration.hpp"
#include "src/models/qwen/hip/ops/hadamard.hpp"
#include "src/models/qwen/hip/output_head.hpp"
#include "src/models/qwen/hip/projection_rows.hpp"
#include "src/models/qwen/launch_plan.hpp"

namespace gufo::hip {

namespace {
struct HeadCall : QwenOutputRow {
  const auto& c() const { return weights.config; }
  template<bool rotated>
  void Norm() {
    const auto* w = static_cast<const float*>(weights.output_norm.data);
    if constexpr (rotated)
      LaunchRMSNormRotated(hidden, w, normed, c().hidden_size, 1e-6F,
                           weights.head_in_rotation, stream);
    else
      LaunchRMSNorm(hidden, w, normed, c().hidden_size, 1e-6F, stream);
  }
  void Dense() {
    LaunchGEMV(weights.output.data, weights.output.type, normed, logits,
               c().vocab_size, c().hidden_size, stream);
  }
  void Exl3() {
    LaunchExl3Projection(weights.output, normed, 1, logits, exl3, stream);
  }
  void Terms() {
    QwenHeadLora(*terms, weights, hidden, normed, plain, logits, c().vocab_size,
                 1);
  }
  void DecodeSample() {
    LaunchBatchedGPUArgmax(logits, sampled, 1, c().GenerationVocabSize(),
                           scratch, stream);
  }
  void PromptSample() {
    LaunchGPUArgmax(logits, sampled, c().GenerationVocabSize(), stream);
  }
};
}  // namespace
models::qwen::TextProgram QwenOutputRow::Bind(const models::QwenModelWeights& w,
                                              bool prefill, bool sample,
                                              bool adapted) {
  using namespace core::plan;
  using H = HeadCall;
  return BuildPlan(models::qwen::TextHead(w, prefill, sample, adapted),
                   {{"head_norm", FamilyKernel<H, &H::Norm<false>>},
                    {"head_rotated", FamilyKernel<H, &H::Norm<true>>},
                    {"head", FamilyKernel<H, &H::Dense>},
                    {"head_exl3", FamilyKernel<H, &H::Exl3>},
                    {"head_terms", FamilyKernel<H, &H::Terms>},
                    {"argmax", FamilyKernel<H, &H::DecodeSample>},
                    {"prompt_argmax", FamilyKernel<H, &H::PromptSample>}});
}
void QwenOutputRow::Run(const models::qwen::TextProgram& program) const {
  HeadCall f{*this};
  core::plan::ExecutePlan(program, &f);
}
namespace {
using namespace core::plan;
using Program = models::qwen::TextProgram;
struct DecodeCall {
  QwenGpuArena& arena;
  const models::QwenModelWeights& weights;
  QwenGpuScratchView s;
  const QwenTerms& lora;
  QwenRecurrentStateIo recurrent_state;
  models::qwen::vision::DeviceInput& vision;
  const float* settings;
  const QwenAbliterationPlan& directions;
  bool residual;
  unsigned pos, groups;
  const models::qwen::ModelConfig& c = weights.config;
  unsigned l{};
  bool fused{};
  const Exl3NormGroup *attn_rotated{}, *ffn_rotated{};
  hipStream_t stream = arena.stream;
  const quant::exl3::ReferenceScratch* exl3 = arena.Exl3Scratch();
  const std::size_t h = c.hidden_size, a = c.AttentionSize(),
                    kv_width = std::size_t(c.num_key_value_heads) * c.head_dim,
                    intermediate = c.intermediate_size;
  const unsigned* position = s.decode.prompt_tokens.data() + 1;
  const std::size_t total_k = arena.GetAttentionKvPlaneElements();
  const auto& w() const { return weights.layers[l]; }
  unsigned attn_layer() const { return l / c.full_attention_interval; }
  float* x() const { return s.decode.normed.data(); }
  float* ctx() const { return s.ssm.out.data(); }
  float* y() const { return s.attention.output.data(); }
  decltype(models::QwenLayerRotation::attn_out_in) writer_rotation{};
  unsigned width{};
  void embed() {
    LaunchEmbeddingLookup(weights.token_embd.data, weights.token_embd.type,
                          s.decode.prompt_tokens.data(), s.decode.hidden.data(),
                          h, stream);
  }
  void image() { vision.Inject(s.decode.hidden.data(), pos, 1, h, 1, stream); }
  void input_norm() {
    LaunchRMSNorm(s.decode.hidden.data(),
                  static_cast<const float*>(w().attn_norm.data),
                  s.decode.normed.data(), h, 1e-6F, stream);
  }
  void input_norm_rotated() {
    LaunchRMSNormRotated(
        s.decode.hidden.data(), static_cast<const float*>(w().attn_norm.data),
        s.decode.normed.data(), h, 1e-6F, w().rotation.attn_in, stream);
  }
  template<bool Ffn>
  void norm_exl3() {
    const auto* group = Ffn ? ffn_rotated : attn_rotated;
    const auto* gamma =
        static_cast<const float*>((Ffn ? w().ffn_norm : w().attn_norm).data);
    if (!LaunchExl3FastRmsNorm(s.decode.hidden.data(), gamma,
                               s.decode.normed.data(), h, 1e-6F,
                               std::span(group->inputs).first(group->count),
                               FastExl3Workspace(*exl3), stream))
      throw std::logic_error("bound EXL3 norm rejected");
  }
  void ffn_norm() {
    LaunchRMSNorm(s.decode.hidden.data(),
                  static_cast<const float*>(w().ffn_norm.data),
                  s.decode.normed.data(), h, 1e-6F, stream);
  }
  void ffn_norm_rotated() {
    LaunchRMSNormRotated(
        s.decode.hidden.data(), static_cast<const float*>(w().ffn_norm.data),
        s.decode.normed.data(), h, 1e-6F, w().rotation.ffn_in, stream);
  }
  template<Exl3Group Group>
  void exl_group() {
    LaunchExl3Group<Group>(w(), s, 1, exl3, stream,
                           Group != Exl3Group::GateUp && attn_rotated);
  }
  void qkv() {
    LaunchFusedQKVProjections(w().attn_q.data, w().attn_q.type, w().attn_k.data,
                              w().attn_k.type, w().attn_v.data, w().attn_v.type,
                              s.decode.normed.data(), s.ssm.qkv.data(),
                              s.attention.k.data(), s.attention.v.data(), 2 * a,
                              kv_width, h, stream);
  }
  void unpack() {
    LaunchUnpackQG(s.ssm.qkv.data(), s.attention.q.data(), s.ssm.gate.data(),
                   c.num_attention_heads, c.head_dim, stream);
  }
  void qk_rope_store() {
    LaunchFusedQKNormRoPEKvWrite(
        s.attention.q.data(), s.attention.k.data(), s.attention.v.data(),
        static_cast<const float*>(w().attn_q_norm.data),
        static_cast<const float*>(w().attn_k_norm.data), s.attention.q.data(),
        s.attention.k.data(), arena.d_kv_cache,
        OffsetIfPresent(arena.d_kv_cache, total_k), arena.d_attention_kv_f16,
        OffsetIfPresent(static_cast<std::uint16_t*>(arena.d_attention_kv_f16),
                        total_k),
        arena.GetKvBlockTable(), attn_layer(), position, arena.GetMaxContext(),
        c.num_attention_heads, c.num_key_value_heads, c.head_dim, c.rotary_dim,
        c.rope_theta, 1e-6F, stream, vision.rope());
  }
  void q_norm() {
    LaunchPerHeadRMSNorm(
        s.attention.q.data(), static_cast<const float*>(w().attn_q_norm.data),
        s.attention.q.data(), c.num_attention_heads, c.head_dim, 1e-6F, stream);
  }
  void k_norm() {
    LaunchPerHeadRMSNorm(
        s.attention.k.data(), static_cast<const float*>(w().attn_k_norm.data),
        s.attention.k.data(), c.num_key_value_heads, c.head_dim, 1e-6F, stream);
  }
  void rope() {
    LaunchRoPE(s.attention.q.data(), s.attention.k.data(),
               c.num_attention_heads, c.num_key_value_heads, c.head_dim,
               c.rotary_dim, position, c.rope_theta, stream, vision.rope());
  }
  void tail_write() {
    LaunchKvarnWriteRows(s.attention.k.data(), s.attention.v.data(),
                         arena.GetKvarnView(), attn_layer(), position, 0, 1,
                         stream);
  }
  void kvarn_attention() {
    LaunchKvarnDecodeAttention(s.attention.q.data(), s.ssm.gate.data(),
                               arena.GetKvarnView(), s.ssm.out.data(),
                               attn_layer(), position, pos, 1, groups, 0,
                               arena.GetKvarnScratch(), stream);
  }
  void split_attention() {
    LaunchAttention(
        s.attention.q.data(), s.attention.k.data(), s.attention.v.data(),
        s.ssm.gate.data(), arena.d_kv_cache,
        OffsetIfPresent(arena.d_kv_cache, total_k), arena.d_attention_kv_f16,
        OffsetIfPresent(static_cast<std::uint16_t*>(arena.d_attention_kv_f16),
                        total_k),
        arena.GetKvBlockTable(), s.ssm.out.data(), attn_layer(), pos,
        arena.GetMaxContext(), c.num_attention_heads, c.num_key_value_heads,
        c.head_dim, stream, s.attention.split_k.data(), fused);
  }
  void attention() {
    LaunchAttention(
        s.attention.q.data(), s.attention.k.data(), s.attention.v.data(),
        s.ssm.gate.data(), arena.d_kv_cache,
        OffsetIfPresent(arena.d_kv_cache, total_k), arena.d_attention_kv_f16,
        OffsetIfPresent(static_cast<std::uint16_t*>(arena.d_attention_kv_f16),
                        total_k),
        arena.GetKvBlockTable(), s.ssm.out.data(), attn_layer(), position,
        arena.GetMaxContext(), c.num_attention_heads, c.num_key_value_heads,
        c.head_dim, stream, fused);
  }
  void ssm_inputs() {
    LaunchFusedSSMInputProjections(
        w().attn_qkv.data, w().attn_qkv.type, w().attn_gate.data,
        w().attn_gate.type, w().ssm_alpha.data, w().ssm_alpha.type,
        w().ssm_beta.data, w().ssm_beta.type, s.decode.normed.data(),
        s.ssm.qkv.data(), s.ssm.gate.data(), s.ssm.alpha.data(),
        s.ssm.beta.data(), h, c.SsmQkvSize(), c.ssm_inner_size,
        c.ssm_time_step_rank, stream);
  }
  void recurrence() {
    LaunchSSMConvRecurrence(
        s.ssm.qkv.data(), static_cast<const float*>(w().ssm_conv1d.data),
        recurrent_state, s.ssm.conv_out.data(), s.ssm.alpha.data(),
        s.ssm.beta.data(), static_cast<const float*>(w().ssm_a.data),
        static_cast<const float*>(w().ssm_dt.data),
        static_cast<const float*>(w().ssm_norm.data), s.ssm.gate.data(),
        s.ssm.out.data(), c.SsmLayerIndex(l), c.SsmQkvSize(), c.ssm_group_count,
        c.ssm_time_step_rank, c.ssm_state_size, c.SsmValueSize(), stream,
        arena.GetSsmReplayCapture(), arena.GetRecurrentStateStorage());
  }
  void qkv_terms() {
    lora.Run(QwenSite::kInputs, l, s.decode.normed.data(), h,
             {{s.ssm.qkv.data(), 2 * a},
              {s.attention.k.data(), kv_width},
              {s.attention.v.data(), kv_width}},
             1);
  }
  void ssm_terms() {
    lora.Run(QwenSite::kInputs, l, x(), h,
             {{s.ssm.qkv.data(), c.SsmQkvSize()},
              {s.ssm.gate.data(), c.ssm_inner_size},
              {s.ssm.alpha.data(), c.ssm_time_step_rank},
              {s.ssm.beta.data(), c.ssm_time_step_rank}},
             1);
  }
  void gate_terms() {
    lora.Run(
        QwenSite::kGateUp, l, x(), h,
        {{s.ffn.gate.data(), intermediate}, {s.ffn.up.data(), intermediate}},
        1);
  }
  void down_terms() {
    lora.Run(QwenSite::kDown, l, s.ffn.activation.data(), intermediate,
             {{s.ffn.out.data(), h}}, 1);
  }
  template<auto Method>
  void projection(const BoundLaunch& op) {
    using namespace models::qwen;
    const auto r = static_cast<TextMatrix>(op.shape.range);
    const auto& weight = w().*text_matrices[r];
    float* outputs[] = {
        s.ssm.alpha.data(), s.ssm.beta.data(), y(), y(), s.ffn.gate.data(),
        s.ffn.up.data(),    s.ffn.out.data()};
    const auto* input = r == Wo || r == Ws ? ctx()
                        : r == Wd          ? s.ffn.activation.data()
                                           : x();
    QwenProjectionRows rows{weight, input,         outputs[r - Wa],
                            1,      op.shape.cols, op.shape.inner,
                            stream, exl3};
    (rows.*Method)();
  }
  void swiglu() {
    LaunchBatchedSwiGLUActivation(s.ffn.gate.data(), s.ffn.up.data(),
                                  s.ffn.activation.data(), nullptr,
                                  intermediate, stream);
  }
  void exl3_mlp() {
    LaunchExl3SwiGLUMlp(w().ffn_gate, w().ffn_up, w().ffn_down,
                        s.decode.normed.data(), 1, s.ffn.gate.data(),
                        s.ffn.up.data(), s.ffn.activation.data(),
                        s.ffn.out.data(), exl3, stream, ffn_rotated);
  }
  void gate_swiglu() {
    LaunchFusedSwiGLUGEMV(w().ffn_gate.data, w().ffn_gate.type, w().ffn_up.data,
                          w().ffn_up.type, s.decode.normed.data(),
                          s.ffn.activation.data(), intermediate, h, stream);
  }
  void rotate_down() {
    LaunchRotateRowsFp32(s.ffn.activation.data(), w().rotation.ffn_down_in, 1,
                         intermediate, stream);
  }

  void rotate_writer() {
    LaunchRotateRowsFp32(ctx(), writer_rotation, 1, width, stream);
  }
  void writer_terms() {
    lora.Run(QwenSite::kWriter, l, ctx(), width, {{y(), h}}, 1);
  }
  void writer_direction() {
    directions.Run(y(), settings, l, adapt::AbliterationPoint::kAttention, 1,
                   stream);
  }
  void mlp_direction() {
    directions.Run(s.ffn.out.data(), settings, l,
                   adapt::AbliterationPoint::kMlp, 1, stream);
  }
  void residual_direction() {
    if (residual)
      directions.Run(s.decode.hidden.data(), settings, l,
                     adapt::AbliterationPoint::kResidual, 1, stream);
  }
  void writer_add() {
    LaunchResidualAdd(s.decode.hidden.data(), y(), s.decode.hidden.data(), h,
                      stream);
  }
  void ffn_add() {
    LaunchResidualAdd(s.decode.hidden.data(), s.ffn.out.data(),
                      s.decode.hidden.data(), h, stream);
  }
  void tap() {
    if (auto j = arena.GetTargetLayerCaptureIndex(l))
      HIP_CHECK(hipMemcpyAsync(arena.d_target_layer_features + *j * h,
                               s.decode.hidden.data(), h * sizeof(float),
                               hipMemcpyDeviceToDevice, stream));
  }
  template<auto Method>
  static constexpr auto family = FamilyKernel<DecodeCall, Method>;
  static KernelTable Kernels() {
    using F = DecodeCall;
    return {{"embed", family<&F::embed>},
            {"image", family<&F::image>},
            {"input_norm", family<&F::input_norm>},
            {"input_norm_rotated", family<&F::input_norm_rotated>},
            {"input_norm_exl3", family<&F::norm_exl3<false>>},
            {"ffn_norm", family<&F::ffn_norm>},
            {"ffn_norm_rotated", family<&F::ffn_norm_rotated>},
            {"ffn_norm_exl3", family<&F::norm_exl3<true>>},
            {"exl3_qkv", family<&F::exl_group<Exl3Group::Attention>>},
            {"exl3_qkvz", family<&F::exl_group<Exl3Group::Recurrent>>},
            {"qkv", family<&F::qkv>},
            {"unpack", family<&F::unpack>},
            {"qk_rope_store", family<&F::qk_rope_store>},
            {"q_norm", family<&F::q_norm>},
            {"k_norm", family<&F::k_norm>},
            {"rope", family<&F::rope>},
            {"tail_write", family<&F::tail_write>},
            {"kvarn_attention", family<&F::kvarn_attention>},
            {"split_attention", family<&F::split_attention>},
            {"attention", family<&F::attention>},
            {"ssm_inputs", family<&F::ssm_inputs>},
            {"recurrence", family<&F::recurrence>},
            {"qkv_terms", family<&F::qkv_terms>},
            {"ssm_terms", family<&F::ssm_terms>},
            {"gate_terms", family<&F::gate_terms>},
            {"down_terms", family<&F::down_terms>},
            {"gemv", family<&F::projection<&QwenProjectionRows::Gemv>>},
            {"swiglu", family<&F::swiglu>},
            {"exl3_mlp", family<&F::exl3_mlp>},
            {"gate_swiglu", family<&F::gate_swiglu>},
            {"rotate_down", family<&F::rotate_down>},
            {"exl3_gate_up", family<&F::exl_group<Exl3Group::GateUp>>},
            {"rotate_writer", family<&F::rotate_writer>},
            {"exl3", family<&F::projection<
                         &QwenProjectionRows::Exl3<Exl3Pass::kDecodeVerify>>>},
            {"writer_terms", family<&F::writer_terms>},
            {"writer_direction", family<&F::writer_direction>},
            {"mlp_direction", family<&F::mlp_direction>},
            {"residual_direction", family<&F::residual_direction>},
            {"writer_add", family<&F::writer_add>},
            {"ffn_add", family<&F::ffn_add>},
            {"tap", family<&F::tap>}};
  }
};
}  // namespace
struct QwenPassPrograms::Decode {
  struct Layer {
    Program mixer[2], ffn[4];
    QwenLayerRouteResolution telemetry;
    unsigned mixer_mask, ffn_mask;
    decltype(models::QwenLayerRotation::attn_out_in) rotation;
    unsigned width;
    bool fused;
    Exl3NormGroup attn_rotated, ffn_rotated;
  };
  std::vector<Layer> layers;
  Program start, end;
};
void QwenGpuExecutor::EmitDecodeRouteTelemetry() const {
  if (!detail::DispatchTelemetryEnabled())
    return;
  for (unsigned i = 0; i < programs_->decode->layers.size(); ++i) {
    const auto& r = programs_->decode->layers[i].telemetry;
    detail::EmitQwenRouteResolution(
        "decode", i, r.plan.full_attention ? "attention" : "ssm",
        r.plan.Fingerprint(), static_cast<unsigned>(r.rejected));
  }
}
void QwenCarry::Pass() {
  pass = arena.PrepareKvarnPass(start, rows, arena.stream);
}
void QwenCarry::Prefill() {
  prefill = arena.PrepareKvarnPrefill(start, rows, arena.stream);
}
void QwenGpuExecutor::BindDecodePlans(QwenPassPrograms& result) const {
  auto plans = std::make_shared<QwenPassPrograms::Decode>();
  const auto kernels = DecodeCall::Kernels();
  const auto& c = weights_.config;
  result.split_k_threshold = detail::SplitKDecodeThreshold(
      c.num_attention_heads, c.num_key_value_heads, c.head_dim);
  const KernelTable carry{
      {"prepare_kvarn_pass", FamilyKernel<QwenCarry, &QwenCarry::Pass>},
      {"prepare_kvarn_prefill", FamilyKernel<QwenCarry, &QwenCarry::Prefill>}};
  for (bool packed : {false, true})
    result.carry[packed] =
        BuildPlan(models::qwen::TextCarry(c.FullAttentionLayerCount(),
                                          arena_.UsesKvarn(), packed),
                  carry);
  plans->start = BuildPlan(models::qwen::TextEmbedding(false), kernels);
  plans->end =
      QwenOutputRow::Bind(weights_, false, true, model_->Terms().HasHead());
  for (unsigned l = 0; l < weights_.layers.size(); ++l) {
    const auto& w = weights_.layers[l];
    const bool attn = w.is_full_attention;
    auto& b = plans->layers.emplace_back();
    b.rotation = attn ? w.rotation.attn_out_in : w.rotation.ssm_out_in;
    b.width = attn ? c.AttentionSize() : c.ssm_inner_size;
    b.telemetry = ResolveQwenLayerRouteWithReasons(
        policy_, QwenExecutionMode::kDecode, attn);
    b.fused = b.telemetry.plan.fuse_qk_norm_rope_kv &&
              detail::IsFusedQkNormSupported(c.head_dim);
    const auto* scratch = arena_.Exl3Scratch();
    b.attn_rotated =
        attn ? Exl3NormGroup::Bind(scratch, c.hidden_size,
                                   {&w.attn_q, &w.attn_k, &w.attn_v})
             : Exl3NormGroup::Bind(scratch, c.hidden_size,
                                   {&w.attn_qkv, &w.attn_gate});
    b.ffn_rotated =
        Exl3NormGroup::Bind(scratch, c.hidden_size, {&w.ffn_gate, &w.ffn_up});
    const auto& sites = model_->Terms();
    auto present = [&](QwenSite site) { return sites.Has(l + 1, site); };
    const models::qwen::TextTerms t{
        present(QwenSite::kInputs), present(QwenSite::kWriter),
        present(QwenSite::kGateUp), present(QwenSite::kDown),
        model_->Abliteration() != nullptr};
    b.mixer_mask =
        attn && !arena_.UsesKvarn() &&
        result.split_k_threshold == detail::kSplitKDecodeAttentionMinContext;
    b.ffn_mask = unsigned(t.gate) | 2 * unsigned(t.down && w.ffn_gate.exl3);
    for (unsigned i = 0; i <= b.mixer_mask; ++i)
      b.mixer[i] = BuildPlan(
          models::qwen::DecodeMixer(c, w, l, b.fused, arena_.UsesKvarn(), i,
                                    b.attn_rotated.count != 0, t),
          kernels);
    for (unsigned i = b.ffn_mask;; i = (i - 1) & b.ffn_mask) {
      b.ffn[i] =
          BuildPlan(models::qwen::DecodeFfn(c, w, l, b.ffn_rotated.count != 0,
                                            i & 1, i & 2, t),
                    kernels);
      if (!i)
        break;
    }
  }
  result.decode = std::move(plans);
}
void QwenGpuExecutor::RunDecodePlan(unsigned pos, bool logits,
                                    QwenRecurrentStateIo state, unsigned groups,
                                    bool split) {
  const auto lora = LoraPass();
  DecodeCall f{arena_,
               weights_,
               arena_.GetScratchView(),
               lora,
               state,
               vision_input_,
               AbliterationDeviceSettings(),
               model_->RowTerms(),
               AbliterationResidualDeviceSettings() != nullptr,
               pos,
               groups};
  auto run = [&](const Program& p) { ExecutePlan(p, &f); };
  run(programs_->decode->start);
  for (const auto& layer : programs_->decode->layers) {
    f.fused = layer.fused;
    f.width = layer.width;
    f.writer_rotation = layer.rotation;
    f.attn_rotated = layer.attn_rotated.count ? &layer.attn_rotated : nullptr;
    f.ffn_rotated = layer.ffn_rotated.count ? &layer.ffn_rotated : nullptr;
    run(layer.mixer[split & layer.mixer_mask]);
    const auto key = unsigned(!lora.Group(QwenSite::kGateUp, f.l).empty()) +
                     2 * unsigned(!lora.Group(QwenSite::kDown, f.l).empty());
    run(layer.ffn[key & layer.ffn_mask]);
    ++f.l;
  }
  if (logits)
    QwenOutputRow{weights_,
                  f.s.decode.hidden.data(),
                  f.s.decode.normed.data(),
                  f.s.decode.logits.data(),
                  f.stream,
                  f.exl3,
                  &lora,
                  lora_plain_,
                  f.s.decode.sampled_token.data(),
                  f.s.ffn.out}
        .Run(programs_->decode->end);
}
}  // namespace gufo::hip
#endif
