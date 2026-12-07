#if defined(ENGINE_ENABLE_HIP)
#include "src/models/qwen/hip/detail/decode_step.hpp"

#include "src/core/hip/hip_utils.hpp"
#include "src/core/text/block_program.hpp"
#include "src/families/decoder/trunk_plan.hpp"
#include "src/kernels/rocm/rotation/ops.hpp"
#include "src/models/qwen/hip/detail/attention_policy.hpp"
#include "src/models/qwen/hip/detail/telemetry.hpp"
#include "src/models/qwen/hip/executor.hpp"
#include "src/models/qwen/hip/lora.hpp"
#include "src/models/qwen/hip/ops.hpp"
#include "src/models/qwen/hip/ops/abliteration.hpp"
#include "src/models/qwen/hip/ops/gemv.hpp"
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
    LaunchExl3Projection(weights.output.exl3, normed, 1, logits, exl3, stream);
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
                   {{"head_norm", FamilyKernel<&H::Norm<false>>},
                    {"head_rotated", FamilyKernel<&H::Norm<true>>},
                    {"head", FamilyKernel<&H::Dense>},
                    {"head_exl3", FamilyKernel<&H::Exl3>},
                    {"head_terms", FamilyKernel<&H::Terms>},
                    {"argmax", FamilyKernel<&H::DecodeSample>},
                    {"prompt_argmax", FamilyKernel<&H::PromptSample>}});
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
  QwenExl3Groups exl_groups{};
  const Exl3NormGroup *attn_rotated{}, *ffn_rotated{};
  hipStream_t stream = arena.stream;
  const quant::exl3::ReferenceScratch* exl3 = arena.Exl3Scratch();
  const std::size_t h = c.hidden_size, a = c.AttentionSize(),
                    kv_width = std::size_t(c.num_key_value_heads) * c.head_dim,
                    intermediate = c.intermediate_size;
  const unsigned* position = s.decode.prompt_tokens.data() + 1;
  QwenAttentionRows views() const {
    return {
        {arena.d_q, arena.d_k, arena.d_v, arena.d_ssm_gate, arena.d_ssm_out},
        arena,
        attn_layer()};
  }
  families::decoder::binding::RowBuffers buffers =
      families::decoder::binding::ProjectionRows(s);
  const auto& w() const { return weights.layers[l]; }
  unsigned attn_layer() const { return c.Decoder().AttentionBefore(l); }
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
                               exl3->FastWorkspace(), stream))
      throw std::logic_error("bound descriptor input norm rejected");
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
    LaunchExl3Group<Group>(w(), s, 1, exl3, stream, exl_groups,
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
    views().Store(w(), c, stream, vision.rope(), position);
  }
  template<bool Key>
  void head_norm() {
    NormalizeHead<false>(QkPorts(arena.d_q, arena.d_k, w(), c).Head<Key>(), 1,
                         c.head_dim, stream);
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
    const auto v = views();
    v.AttendRow(v, c, stream, pos, s.attention.split_k.data(), fused);
  }
  void attention() {
    const auto v = views();
    v.AttendRow(v, c, stream, position, fused);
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
  using Group = families::decoder::ColumnGroup;
  template<Group group>
  void group_terms() {
    const auto ports = BindMixerOperands(c, buffers);
    constexpr auto site =
        group == Group::GateUp ? QwenSite::kGateUp : QwenSite::kInputs;
    ports.Visit<group>(
        [&](const auto& columns) { lora.Run(site, l, x(), h, columns, 1); });
  }
  void down_terms() {
    lora.Run(QwenSite::kDown, l, s.ffn.activation.data(), intermediate,
             {{s.ffn.out.data(), h}}, 1);
  }
  QwenProjectionRows projection(const BoundLaunch& op) const {
    auto role = static_cast<models::qwen::TextMatrix>(op.shape.range);
    const auto [input, output] = BindRows(buffers, role);
    return {w().*models::qwen::text_matrices[role],
            input,
            output,
            1,
            op.shape.cols,
            op.shape.inner,
            stream,
            exl3};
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
                        s.ffn.out.data(), exl3, stream, exl_groups.gate_up,
                        exl_groups.mlp, ffn_rotated);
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
  static KernelTable Kernels() {
    using F = DecodeCall;
    return {{"embed", FamilyKernel<&F::embed>},
            {"image", FamilyKernel<&F::image>},
            {"input_norm", FamilyKernel<&F::input_norm>},
            {"input_norm_rotated", FamilyKernel<&F::input_norm_rotated>},
            {"input_norm_exl3", FamilyKernel<&F::norm_exl3<false>>},
            {"ffn_norm", FamilyKernel<&F::ffn_norm>},
            {"ffn_norm_rotated", FamilyKernel<&F::ffn_norm_rotated>},
            {"ffn_norm_exl3", FamilyKernel<&F::norm_exl3<true>>},
            {"exl3_qkv", FamilyKernel<&F::exl_group<Exl3Group::Attention>>},
            {"exl3_qkvz", FamilyKernel<&F::exl_group<Exl3Group::Recurrent>>},
            {"qkv", FamilyKernel<&F::qkv>},
            {"unpack", FamilyKernel<&F::unpack>},
            {"qk_rope_store", FamilyKernel<&F::qk_rope_store>},
            {"q_norm", FamilyKernel<&F::head_norm<false>>},
            {"k_norm", FamilyKernel<&F::head_norm<true>>},
            {"rope", FamilyKernel<&F::rope>},
            {"tail_write", FamilyKernel<&F::tail_write>},
            {"kvarn_attention", FamilyKernel<&F::kvarn_attention>},
            {"split_attention", FamilyKernel<&F::split_attention>},
            {"attention", FamilyKernel<&F::attention>},
            {"ssm_inputs", FamilyKernel<&F::ssm_inputs>},
            {"recurrence", FamilyKernel<&F::recurrence>},
            {"qkv_terms", FamilyKernel<&F::group_terms<Group::Qkv>>},
            {"ssm_terms", FamilyKernel<&F::group_terms<Group::Recurrent>>},
            {"gate_terms", FamilyKernel<&F::group_terms<Group::GateUp>>},
            {"down_terms", FamilyKernel<&F::down_terms>},
            {"gemv",
             core::plan::ViewKernel<&F::projection, &QwenProjectionRows::Gemv>},
            {"swiglu", FamilyKernel<&F::swiglu>},
            {"exl3_mlp", FamilyKernel<&F::exl3_mlp>},
            {"gate_swiglu", FamilyKernel<&F::gate_swiglu>},
            {"rotate_down", FamilyKernel<&F::rotate_down>},
            {"exl3_gate_up", FamilyKernel<&F::exl_group<Exl3Group::GateUp>>},
            {"rotate_writer", FamilyKernel<&F::rotate_writer>},
            {"exl3", core::plan::ViewKernel<
                         &F::projection,
                         &QwenProjectionRows::Exl3<Exl3Pass::kDecodeVerify>>},
            {"writer_terms", FamilyKernel<&F::writer_terms>},
            {"writer_direction", FamilyKernel<&F::writer_direction>},
            {"mlp_direction", FamilyKernel<&F::mlp_direction>},
            {"residual_direction", FamilyKernel<&F::residual_direction>},
            {"writer_add", FamilyKernel<&F::writer_add>},
            {"ffn_add", FamilyKernel<&F::ffn_add>},
            {"tap", FamilyKernel<&F::tap>}};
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
  core::plan::BlockProgram trunk;
};
namespace {
struct DecodeTrunk {
  DecodeCall& f;
  const QwenPassPrograms& programs;
  bool split;

  bool Mix(const core::plan::BoundLaunch& op) {
    f.l = op.reads.front().index;
    const auto& layer = programs.decode->layers[f.l];
    f.fused = layer.fused;
    f.exl_groups = programs.exl3[f.l];
    f.width = layer.width;
    f.writer_rotation = layer.rotation;
    f.attn_rotated = layer.attn_rotated.count ? &layer.attn_rotated : nullptr;
    f.ffn_rotated = layer.ffn_rotated.count ? &layer.ffn_rotated : nullptr;
    return ExecutePlan(layer.mixer[split & layer.mixer_mask], &f);
  }
  bool Feed(const core::plan::BoundLaunch& op) {
    const auto& layer = programs.decode->layers[op.reads.front().index];
    const auto key =
        unsigned(
            !f.lora.Group(QwenSite::kGateUp, op.reads.front().index).empty()) +
        2 * unsigned(
                !f.lora.Group(QwenSite::kDown, op.reads.front().index).empty());
    return ExecutePlan(layer.ffn[key & layer.ffn_mask], &f);
  }
};
}  // namespace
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
      {"prepare_kvarn_pass", FamilyKernel<&QwenCarry::Pass>},
      {"prepare_kvarn_prefill", FamilyKernel<&QwenCarry::Prefill>}};
  for (bool packed : {false, true})
    result.carry[packed] =
        BuildPlan(models::qwen::TextCarry(c.FullAttentionLayerCount(),
                                          arena_.UsesKvarn(), packed),
                  carry);
  plans->start = BuildPlan(models::qwen::TextEmbedding(false), kernels);
  plans->end =
      QwenOutputRow::Bind(weights_, false, true, model_->Terms().HasHead());
  for (const auto block : c.Decoder().Layers()) {
    const auto l = block.position.layer;
    const auto& w = weights_.layers[l];
    const bool attn = !block.mixer.recurrent;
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
    b.ffn_mask =
        unsigned(t.gate) |
        2 * unsigned(t.down &&
                     families::decoder::HasDescriptorProjection(
                         w.ffn_gate, c.intermediate_size, c.hidden_size));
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
  plans->trunk = {families::decoder::TrunkPlan(c.Decoder()),
                  {{"attention", FamilyKernel<&DecodeTrunk::Mix>},
                   {"recurrent", FamilyKernel<&DecodeTrunk::Mix>},
                   {"feed forward", FamilyKernel<&DecodeTrunk::Feed>}}};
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
  DecodeTrunk trunk{f, *programs_, split};
  if (!arena_.runtime.Run(programs_->decode->start, &f) ||
      !arena_.runtime.Run(programs_->decode->trunk.launches(), &trunk))
    throw std::runtime_error("decode launch failed");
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
