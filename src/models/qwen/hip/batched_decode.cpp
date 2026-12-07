#if defined(ENGINE_ENABLE_HIP)
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <exception>
#include <stdexcept>
#include <string_view>
#include <vector>

#include "src/core/hip/hip_utils.hpp"
#include "src/core/text/batch_rows.hpp"
#include "src/models/qwen/batch_plan.hpp"
#include "src/models/qwen/hip/detail/attention_policy.hpp"
#include "src/models/qwen/hip/detail/decode_step.hpp"
#include "src/models/qwen/hip/executor.hpp"
#include "src/models/qwen/hip/lora.hpp"
#include "src/models/qwen/hip/ops.hpp"
#include "src/models/qwen/hip/ops/abliteration.hpp"
#include "src/models/qwen/hip/ops/hadamard.hpp"
#include "src/models/qwen/hip/projection_rows.hpp"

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

}  // namespace

namespace batch = models::qwen::batch;
using namespace models::qwen::batch;
using Op = core::plan::BoundLaunch;
using core::plan::FamilyKernel;

struct QwenPassPrograms::Batch {
  std::deque<core::plan::PlanCache<Layout>> layers;
  std::vector<Op> pass[2];
};

// The plan owns matrix formats and launch order. This frame binds rows to
// each participant's cache; no participant can address another's SSM or KV.
struct QwenGpuExecutor::BatchFrame {
  QwenGpuExecutor& owner;
  const QwenGpuScratchView& s;
  std::span<BatchLane> lanes;
  unsigned rows;
  bool verify, upload_positions;
  float *logits, *features, *plain;
  QwenTerms terms;
  QwenAbliterationBatch writers, residuals;
  QwenGpuArena& arena = owner.arena_;
  const models::QwenModelWeights& weights = owner.weights_;
  const models::qwen::ModelConfig& c = weights.config;
  const unsigned h = c.hidden_size, a = c.AttentionSize(),
                 kv = c.num_key_value_heads * c.head_dim,
                 ff = c.intermediate_size;
  hipStream_t st = arena.stream;
  unsigned layer = 0, stride = c.ssm_time_step_rank;
  const unsigned pass_class =
      unsigned(verify) * Verify |
      unsigned(rows >= 2 && std::size_t{rows} * 2 * ff * sizeof(float) <=
                                s.decode.weight_bf16.size_bytes()) *
          PackedRows |
      unsigned(ggml::PackedSwiGluRows(rows)) * FusedRows |
      unsigned(std::size_t{rows} * 2 * stride * sizeof(float) <=
               s.decode.weight_bf16.size_bytes()) *
          ControlRows;
  families::decoder::binding::RowBuffers buffers =
      families::decoder::binding::ProjectionRows(s, logits);
  const models::QwenLayerWeights& l() const { return weights.layers[layer]; }
  float* read(const Op& op, unsigned i = 0) const {
    return buffers[op.reads[i].index];
  }
  float* write(const Op& op) const { return buffers[op.writes[0].index]; }
  auto& matrix(const Op& op) const {
    auto id = op.reads[1].index;
    return id == Head ? weights.output : l().*matrices[id];
  }
  template<class Item>
  static BatchFrame Bind(QwenGpuExecutor& owner, const QwenGpuScratchView& s,
                         std::span<const Item> items, unsigned rows,
                         bool upload_positions, float* logits,
                         float* features = nullptr) {
    constexpr bool verify = std::is_same_v<Item, QwenGpuVerificationItem>;
    auto& arena = owner.arena_;
    auto lanes = std::span(owner.batch_lanes_).first(items.size());
    auto sequences = s.ssm.sequences.first(items.size());
    unsigned offset = 0;
    for (std::size_t i = 0; i < items.size(); ++i) {
      const auto& item = items[i];
      auto& e = *item.executor;
      auto& state = e.arena_;
      const auto tokens = [&]() -> std::span<const tokenization::TokenId> {
        if constexpr (verify)
          return item.tokens;
        else
          return {&item.token_id, 1};
      }();
      const auto count = static_cast<unsigned>(tokens.size());
      auto& lane = lanes[i];
      lane = {&e, offset, count, item.position, {}, state.d_split_k_attention};
      if constexpr (!verify)
        lane.split_k =
            std::size_t{lane.position} + 1 >= owner.programs_->split_k_threshold
                ? arena.d_split_k_attention
                : nullptr;
      auto replay = state.GetSsmReplayCapture();
      replay.position = s.decode.prompt_tokens.data() + offset;
      sequences[i] = {{},
                      replay,
                      offset,
                      count,
                      e.AbliterationDeviceSettings(),
                      e.AbliterationResidualDeviceSettings()};
      for (unsigned r = 0; r < count; ++r) {
        s.decode.host_tokens[offset + r] = tokens[r];
        s.decode.host_positions[offset + r] = item.position + r;
      }
      offset += count;
    }
    HIP_CHECK(hipMemcpyAsync(
        s.decode.prompt_tokens.data(), s.decode.host_tokens.data(),
        rows * sizeof(unsigned), hipMemcpyHostToDevice, arena.stream));
    float* plain = nullptr;
    const auto terms = BatchTerms(
        items, [&](std::size_t i) { return lanes[i].offset + lanes[i].size; },
        arena.stream, &plain);
    owner.EmitDecodeRouteTelemetry();
    return {
        owner,
        s,
        lanes,
        rows,
        verify,
        upload_positions,
        logits,
        features,
        plain,
        terms,
        QwenAbliterationBatch::From(sequences, s.ssm.device_sequences, false),
        QwenAbliterationBatch::From(sequences, s.ssm.device_sequences, true)};
  }
  void flush() {
    for (auto& lane : lanes)
      lane.kvarn =
          lane.executor->arena_.PrepareKvarnPass(lane.position, lane.size, st);
  }
  void embed(const Op&) {
    LaunchBatchedEmbeddingLookup(
        weights.token_embd.data, weights.token_embd.type,
        s.decode.prompt_tokens.data(), buffers[Hidden], rows, h, st);
  }
  void vision(const Op&) {
    for (auto lane : lanes)
      lane.executor->VisionInput().Inject(
          buffers[Hidden] + std::size_t{lane.offset} * h, lane.position,
          lane.size, h, 1, st);
  }
  void positions(const Op&) {
    // Claim recurrent destinations only after every participant's KV carry
    // succeeds. A rejected carry must leave a saved live state untouched.
    auto sequences = s.ssm.sequences.first(lanes.size());
    for (std::size_t i = 0; i < lanes.size(); ++i) {
      const auto& lane = lanes[i];
      auto& state = lane.executor->arena_;
      sequences[i].state = state.BeginRecurrentWrite();
      for (unsigned r = 0; r < lane.size; ++r)
        state.MarkSsmReplayPosition(lane.position + r, r + 1 == lane.size);
    }
    if (sequences.size() > 1)
      HIP_CHECK(hipMemcpyAsync(s.ssm.device_sequences, sequences.data(),
                               sequences.size_bytes(), hipMemcpyHostToDevice,
                               st));
    if (upload_positions)
      HIP_CHECK(hipMemcpyAsync(
          s.decode.prompt_tokens.data(), s.decode.host_positions.data(),
          rows * sizeof(unsigned), hipMemcpyHostToDevice, st));
  }
  void layer_ops(const Op& op) {
    layer = op.layer;
    stride = c.ssm_time_step_rank;
    buffers[Alpha] = s.ssm.alpha.data();
    buffers[Beta] = s.ssm.beta.data();
    const unsigned key =
        pass_class |
        unsigned(!terms.Group(QwenSite::kGateUp, layer).empty()) * SplitGate |
        unsigned(!terms.Group(QwenSite::kDown, layer).empty()) * SplitDown;
    core::plan::ExecutePlan(owner.programs_->batch->layers[layer][key].launches,
                            this);
  }
  template<auto Weight, auto Rotation, bool Rotated>
  void norm(const Op& op) {
    const auto* gamma = static_cast<const float*>((l().*Weight).data);
    if constexpr (Rotated)
      LaunchBatchedRMSNormRotated(read(op), gamma, write(op), nullptr, rows, h,
                                  1e-6F, l().rotation.*Rotation, st);
    else
      LaunchBatchedRMSNorm(read(op), gamma, write(op), nullptr, rows, h, 1e-6F,
                           st);
  }
  template<bool Rotated>
  void head_norm(const Op& op) {
    const auto* gamma = static_cast<const float*>(weights.output_norm.data);
    if constexpr (Rotated)
      LaunchBatchedRMSNormRotated(read(op), gamma, write(op), nullptr, rows, h,
                                  1e-6F, weights.head_in_rotation, st);
    else
      LaunchBatchedRMSNorm(read(op), gamma, write(op), nullptr, rows, h, 1e-6F,
                           st);
  }
  QwenProjectionRows projection(const Op& op) {
    return {matrix(op),    read(op),       write(op), rows,
            op.shape.cols, op.shape.inner, st,        arena.Exl3Scratch()};
  }
  template<Exl3Group Group>
  void exl_group() {
    LaunchExl3Group<Group>(l(), s, rows, arena.Exl3Scratch(), st,
                           owner.programs_->exl3[layer]);
  }
  void unpack(const Op&) {
    LaunchBatchedUnpackQG(buffers[Qkv], buffers[Q], buffers[Gate], rows,
                          c.num_attention_heads, c.head_dim, st);
  }
  template<Row Slot>
  void qknorm(const Op&) {
    NormalizeHead<true>(
        QkPorts(buffers[Q], buffers[K], l(), c).Head<Slot == K>(), rows,
        c.head_dim, st);
  }
  using Group = families::decoder::ColumnGroup;
  template<Group group>
  void group_terms() {
    auto ports = BindMixerOperands(c, buffers);
    ports.rank = stride;
    constexpr auto site =
        group == Group::GateUp ? QwenSite::kGateUp : QwenSite::kInputs;
    ports.Visit<group>([&](const auto& columns) {
      terms.Run(site, layer, buffers[Norm], h, columns, rows);
    });
  }
  void writer_terms(const Op& op) {
    terms.Run(QwenSite::kWriter, layer, read(op), op.shape.inner,
              {{write(op), h}}, rows);
  }
  void down_terms(const Op&) {
    terms.Run(QwenSite::kDown, layer, buffers[Activation], ff,
              {{buffers[FfnOut], h}}, rows);
  }
  void head_terms(const Op&) {
    QwenHeadLora(terms, weights, buffers[Hidden], buffers[Norm], plain, logits,
                 c.vocab_size, rows);
  }
  void set_controls(const Op&) {
    const auto cols = families::decoder::ColumnPair::Packed(2 * stride, stride);
    buffers[Alpha] = buffers[Packed];
    buffers[Beta] = cols.Second(buffers[Packed]);
    stride = cols.first_stride;
  }
  void recurrence(const Op&) {
    LaunchSSMConvRecurrenceBatch(
        buffers[Qkv], static_cast<const float*>(l().ssm_conv1d.data),
        s.ssm.conv_out.data(), buffers[Alpha], buffers[Beta],
        static_cast<const float*>(l().ssm_a.data),
        static_cast<const float*>(l().ssm_dt.data),
        static_cast<const float*>(l().ssm_norm.data), buffers[Gate],
        buffers[Context], s.ssm.sequences.first(lanes.size()),
        s.ssm.device_sequences, c.SsmLayerIndex(layer), c.SsmQkvSize(),
        c.ssm_group_count, c.ssm_time_step_rank, c.ssm_state_size,
        c.SsmValueSize(), stride, c.ssm_inner_size, st,
        arena.GetRecurrentStateStorage());
  }
  template<auto Signs>
  void rotate(const Op& op) {
    LaunchRotateRowsFp32(read(op), l().rotation.*Signs, rows, op.shape.inner,
                         st);
  }
  template<adapt::AbliterationPoint P>
  void direction(const Op& op) {
    owner.model_->RowTerms().Run(
        read(op),
        P == adapt::AbliterationPoint::kResidual ? residuals : writers, layer,
        P, rows, st);
  }
  void residual(const Op& op) {
    LaunchBatchedResidualAdd(read(op), read(op, 1), write(op), rows, h, st);
  }
  void exl_ffn(const Op&) {
    LaunchExl3SwiGLUMlp(l().ffn_gate, l().ffn_up, l().ffn_down, buffers[Norm],
                        rows, buffers[FfnGate], buffers[Up],
                        buffers[Activation], buffers[FfnOut],
                        arena.Exl3Scratch(), st, owner.programs_->exl3[layer]);
  }
  void packed_fused(const Op&) {
    if (!TryLaunchPackedQuantSwiGLUFp32(l().ffn_gate.type, l().ffn_gate.data,
                                        buffers[Norm], buffers[Activation],
                                        rows, ff, h, st))
      throw std::logic_error("invalid packed gate plan");
  }
  void packed_swiglu(const Op&) {
    LaunchPackedSwiGLUActivation(buffers[Packed], buffers[Activation], rows, ff,
                                 st);
  }
  void swiglu(const Op&) {
    LaunchBatchedSwiGLUActivation(buffers[FfnGate], buffers[Up],
                                  buffers[Activation], nullptr,
                                  std::size_t{rows} * ff, st);
  }
  void argmax(const Op&) {
    LaunchBatchedGPUArgmax(logits, s.decode.prompt_tokens.data(), rows,
                           c.GenerationVocabSize(), s.ffn.out, st,
                           c.vocab_size);
  }
  QwenAttentionRows views(const BatchLane& lane) const {
    const families::decoder::AttentionOperands base{
        buffers[Q], buffers[K], buffers[V], buffers[Gate], buffers[Context]};
    return {base.Rows(lane.offset, a, kv, a), lane.executor->arena_,
            c.Decoder().AttentionBefore(layer)};
  }
  void fused_qk(const Op&) {
    for (const auto& lane : lanes)
      views(lane).Store(l(), c, st, lane.executor->VisionInput().rope(),
                        lane.position, lane.size);
  }
  void rope(const Op&) {
    for (const auto& lane : lanes) {
      auto v = views(lane);
      for (std::size_t r = 0; r < lane.size; ++r)
        LaunchRoPE(v.q + r * a, v.k + r * kv, c.num_attention_heads,
                   c.num_key_value_heads, c.head_dim, c.rotary_dim,
                   lane.position + r, c.rope_theta, st,
                   lane.executor->VisionInput().rope());
    }
  }
  void attention(const Op&) {
    for (const auto& lane : lanes) {
      auto v = views(lane);
      for (std::size_t r = 0; r < lane.size; ++r) {
        const unsigned pos = lane.position + r;

        const auto row = v.Rows(r, a, kv, a);
        v.AttendRow(row, c, st, pos, lane.split_k);
      }
    }
  }
  void causal(const Op&) {
    for (const auto& lane : lanes) {
      auto v = views(lane);
      auto work = s.attention.split_k;
      if (s.decode.weight_bf16.size_bytes() >= lane.size * work.size_bytes())
        work = {buffers[Packed], lane.size * work.size()};
      LaunchCausalDecodeAttention(
          v.q, v.gate, v.kc, v.vc, v.kh, v.vh, v.state.GetKvBlockTable(), v.out,
          v.layer, lane.position, lane.size, v.state.GetMaxContext(),
          c.num_attention_heads, c.num_key_value_heads, c.head_dim, st, work);
    }
  }
  void kvarn_write(const Op&) {
    for (const auto& lane : lanes) {
      auto v = views(lane);
      LaunchKvarnWriteRows(v.k, v.v, v.state.GetKvarnView(), v.layer, nullptr,
                           lane.position, 1, st);
    }
  }
  void kvarn_decode(const Op&) {
    for (const auto& lane : lanes) {
      auto v = views(lane);
      LaunchKvarnDecodeAttention(v.q, v.gate, v.state.GetKvarnView(), v.out,
                                 v.layer, nullptr, lane.position, 1,
                                 lane.kvarn.read_groups, 0,
                                 v.state.GetKvarnScratch(), st);
    }
  }
  void kvarn_pass(const Op&) {
    for (const auto& lane : lanes) {
      auto v = views(lane);
      LaunchKvarnPassAttention(v.q, v.k, v.v, v.gate, v.state.GetKvarnView(),
                               v.out, v.layer, lane.position, lane.size,
                               lane.kvarn, v.state.GetKvarnScratch(), st);
    }
  }
  void capture_decode(const Op&) {
    for (const auto& lane : lanes) {
      auto& state = lane.executor->arena_;
      if (auto tap = state.GetTargetLayerCaptureIndex(layer))
        HIP_CHECK(hipMemcpyAsync(state.d_target_layer_features + *tap * h,
                                 buffers[Hidden] + std::size_t{lane.offset} * h,
                                 h * sizeof(float), hipMemcpyDeviceToDevice,
                                 st));
    }
  }
  void capture_verify(const Op&) {
    if (owner.capture_prompt_hidden_)
      if (auto tap = arena.GetTargetLayerCaptureIndex(layer))
        HIP_CHECK(hipMemcpy2DAsync(
            features + *tap * h,
            arena.GetTargetLayerCapture().size() * h * sizeof(float),
            buffers[Hidden], h * sizeof(float), h * sizeof(float), rows,
            hipMemcpyDeviceToDevice, st));
  }
  void save_hidden(const Op&) {
    const auto feature_width = arena.GetTargetLayerCapture().size() * h;
    for (const auto& lane : lanes) {
      auto& e = *lane.executor;
      const auto end = std::size_t{lane.offset} + lane.size - 1;
      if (owner.capture_prompt_hidden_) {
        const auto width = feature_width ? feature_width : h;
        const auto* base = feature_width ? features : buffers[Hidden];
        HIP_CHECK(hipMemcpyAsync(e.h_verification_hidden_.data(),
                                 base + std::size_t{lane.offset} * width,
                                 lane.size * width * sizeof(float),
                                 hipMemcpyDeviceToHost, st));
        if (feature_width)
          HIP_CHECK(hipMemcpyAsync(
              e.arena_.d_target_layer_features, features + end * feature_width,
              feature_width * sizeof(float), hipMemcpyDeviceToDevice, st));
      }
      if (&e == &owner)
        e.last_hidden_offset_ = (lane.size - 1) * h;
      else {
        HIP_CHECK(hipMemcpyAsync(e.arena_.d_hidden, buffers[Hidden] + end * h,
                                 h * sizeof(float), hipMemcpyDeviceToDevice,
                                 st));
        e.last_hidden_offset_ = 0;
      }
    }
  }
  static core::plan::KernelTable Kernels() {
    using F = BatchFrame;
    using L = models::QwenLayerWeights;
    using R = models::QwenLayerRotation;
    using P = adapt::AbliterationPoint;
    return {
        {"KvarnFlush", FamilyKernel<&F::flush>},
        {"BatchedEmbeddingLookup", FamilyKernel<&F::embed>},
        {"VisionInject", FamilyKernel<&F::vision>},
        {"Positions", FamilyKernel<&F::positions>},
        {"Layer", FamilyKernel<&F::layer_ops>},
        {"CaptureDecode", FamilyKernel<&F::capture_decode>},
        {"CaptureVerify", FamilyKernel<&F::capture_verify>},
        {"SaveVerifyHidden", FamilyKernel<&F::save_hidden>},
        {"HeadNorm", FamilyKernel<&F::head_norm<false>>},
        {"HeadNormRotated", FamilyKernel<&F::head_norm<true>>},
        {"QNorm", FamilyKernel<&F::qknorm<Q>>},
        {"KNorm", FamilyKernel<&F::qknorm<K>>},
        {"Exl3Projection",
         core::plan::ViewKernel<&F::projection, &QwenProjectionRows::Exl3<
                                                    Exl3Pass::kDecodeVerify>>},
        {"ExactBf16GEMMFp32SmallBatch",
         core::plan::ViewKernel<&F::projection, &QwenProjectionRows::Bf16>},
        {"BatchedQuantGEMMFp32",
         core::plan::ViewKernel<&F::projection, &QwenProjectionRows::Quant>},
        {"GEMV",
         core::plan::ViewKernel<&F::projection, &QwenProjectionRows::Gemv>},
        {"Exl3Qkv", FamilyKernel<&F::exl_group<Exl3Group::Attention>>},
        {"Exl3QkvGate", FamilyKernel<&F::exl_group<Exl3Group::Recurrent>>},
        {"BatchedUnpackQG", FamilyKernel<&F::unpack>},
        {"BatchedFusedQKNormRoPEKvWrite", FamilyKernel<&F::fused_qk>},
        {"RoPE", FamilyKernel<&F::rope>},
        {"KvarnWriteRows", FamilyKernel<&F::kvarn_write>},
        {"KvarnPassAttention", FamilyKernel<&F::kvarn_pass>},
        {"KvarnDecodeAttention", FamilyKernel<&F::kvarn_decode>},
        {"CausalDecodeAttention", FamilyKernel<&F::causal>},
        {"Attention", FamilyKernel<&F::attention>},
        {"AttnNorm", FamilyKernel<&F::norm<&L::attn_norm, &R::attn_in, false>>},
        {"AttnNormRotated",
         FamilyKernel<&F::norm<&L::attn_norm, &R::attn_in, true>>},
        {"FfnNorm", FamilyKernel<&F::norm<&L::ffn_norm, &R::ffn_in, false>>},
        {"FfnNormRotated",
         FamilyKernel<&F::norm<&L::ffn_norm, &R::ffn_in, true>>},
        {"PackedControls", FamilyKernel<&F::set_controls>},
        {"SSMConvRecurrenceBatch", FamilyKernel<&F::recurrence>},
        {"RotateAttention", FamilyKernel<&F::rotate<&R::attn_out_in>>},
        {"RotateSsm", FamilyKernel<&F::rotate<&R::ssm_out_in>>},
        {"RotateDown", FamilyKernel<&F::rotate<&R::ffn_down_in>>},
        {"WriterTerms", FamilyKernel<&F::writer_terms>},
        {"QkvTerms", FamilyKernel<&F::group_terms<Group::Qkv>>},
        {"SsmTerms", FamilyKernel<&F::group_terms<Group::Recurrent>>},
        {"GateTerms", FamilyKernel<&F::group_terms<Group::GateUp>>},
        {"DownTerms", FamilyKernel<&F::down_terms>},
        {"HeadTerms", FamilyKernel<&F::head_terms>},
        {"AttentionDirection", FamilyKernel<&F::direction<P::kAttention>>},
        {"FfnDirection", FamilyKernel<&F::direction<P::kMlp>>},
        {"ResidualDirection", FamilyKernel<&F::direction<P::kResidual>>},
        {"ResidualAdd", FamilyKernel<&F::residual>},
        {"Exl3SwiGLUMlp", FamilyKernel<&F::exl_ffn>},
        {"Exl3GateUp", FamilyKernel<&F::exl_group<Exl3Group::GateUp>>},
        {"PackedQuantSwiGLU", FamilyKernel<&F::packed_fused>},
        {"PackedSwiGLU", FamilyKernel<&F::packed_swiglu>},
        {"BatchedSwiGLU", FamilyKernel<&F::swiglu>},
        {"BatchedGPUArgmax", FamilyKernel<&F::argmax>},
    };
  }
};
void QwenGpuExecutor::BindBatchPlans(QwenPassPrograms& result) const {
  auto plans = std::make_shared<QwenPassPrograms::Batch>();
  const auto kernels = BatchFrame::Kernels();
  const auto& sites = model_->Terms();
  for (const auto block : weights_.config.Decoder().Layers()) {
    const auto i = block.position.layer;
    const auto& layer = weights_.layers[i];
    const auto term = [&](QwenSite site) { return sites.Has(1 + i, site); };
    const batch::Terms t{term(QwenSite::kInputs), term(QwenSite::kWriter),
                         term(QwenSite::kGateUp), term(QwenSite::kDown),
                         model_->Abliteration() != nullptr};
    const LayerShape shape(layer, weights_.config, policy_);
    const unsigned mask = Verify | (shape.control ? ControlRows : 0U) |
                          (shape.packed ? PackedRows | FusedRows : 0U) |
                          (t.gate ? SplitGate : 0U) | (t.down ? SplitDown : 0U);
    plans->layers.emplace_back(mask, shape, [&](Layout layout) {
      return LayerPlan(i, layer, weights_.config,
                       policy_.UsesKvarnAttentionKv(), t, layout, kernels);
    });
  }
  for (bool verify : {false, true})
    plans->pass[verify] =
        PassPlan(weights_, verify, policy_.UsesKvarnAttentionKv(),
                 sites.HasHead(), kernels);
  result.batch = std::move(plans);
}

std::vector<tokenization::TokenId> QwenGpuExecutor::ForwardTokenBatch(
    std::span<const QwenGpuBatchItem> items) {
  for (const auto& item : items)
    if (item.executor)
      item.executor->CheckBatchLane(item.position);
  if (items.size() < 2) {
    throw std::invalid_argument(
        "Qwen GPU decode batch requires at least two sessions");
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
  const PassScratchLease pass_scratch(*coordinator);
  const DrainOnUnwind drain(coordinator->arena_.stream);
  if (items.size() > coordinator->arena_.GetMaxBatch()) {
    throw std::length_error(
        "Qwen GPU decode width exceeds the coordinator arena capacity");
  }

  bool capture_replay = false;
  std::vector<models::qwen::ContinuationWrite> writes(items.size());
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
    executor.last_hidden_offset_ = 0;
  }
  const std::size_t batch_size = items.size();
  const auto& weights = coordinator->weights_;
  const auto& config = weights.config;
  auto& arena = coordinator->arena_;
  const auto scratch = arena.GetScratchView(batch_size);
  const std::size_t hidden_size = config.hidden_size;
  const std::size_t vocab_size = config.vocab_size;

  coordinator->EnsureVerificationLogits(batch_size);
  auto pass =
      BatchFrame::Bind(*coordinator, scratch, items, batch_size, capture_replay,
                       coordinator->d_verification_logits_);
  coordinator->arena_.runtime.Run(coordinator->programs_->batch->pass[0],
                                  &pass);
  auto host_frontiers = scratch.decode.host_predictions;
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
  return {host_frontiers.begin(), host_frontiers.end()};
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
  if (items.empty() || items.front().executor == nullptr) {
    throw std::invalid_argument("Qwen verification requires a coordinator");
  }
  auto& coordinator = *items.front().executor;
  const PassScratchLease pass_scratch(coordinator);
  const DrainOnUnwind drain(coordinator.arena_.stream);
  auto& arena_ = coordinator.arena_;
  const auto& weights_ = coordinator.weights_;
  const auto& config = weights_.config;
  const bool capture_prompt_hidden_ = coordinator.capture_prompt_hidden_;
  const auto policy = coordinator.policy_.Fingerprint();
  if (items.size() > arena_.GetMaxBatch())
    throw std::length_error(
        "Qwen verification exceeds coordinator scratch capacity");
  const auto packed = core::BatchRows::Pack(
      items.size(), arena_.GetMaxBatch(),
      [&](auto i) { return items[i].executor; },
      [&](auto i) { return items[i].tokens.size(); });
  using Error = core::BatchRows::Error;
  if (packed.error == Error::Capacity)
    throw std::length_error(
        "Qwen verification exceeds coordinator scratch capacity");
  if (packed.error == Error::Duplicate)
    throw std::invalid_argument("Qwen verification repeats a session");
  if (packed.error != Error::None)
    throw std::invalid_argument(
        "Qwen verification has incompatible sessions or token counts");
  const std::size_t batch_size = packed.total;
  for (std::size_t index = 0; index < items.size(); ++index) {
    const auto& item = items[index];
    const auto* executor = item.executor;
    if (executor->model_ != coordinator.model_ ||
        executor->policy_.Fingerprint() != policy ||
        executor->capture_prompt_hidden_ != capture_prompt_hidden_ ||
        !std::ranges::equal(executor->arena_.GetTargetLayerCapture(),
                            arena_.GetTargetLayerCapture())) {
      throw std::invalid_argument(
          "Qwen verification has incompatible sessions or token counts");
    }
    if (std::ranges::any_of(item.tokens,
                            [&](auto id) { return id >= config.vocab_size; }))
      throw std::out_of_range("Qwen verification token outside the vocabulary");
    if (!core::BatchRows::FitsContext(item.position, item.tokens.size(),
                                      executor->arena_.GetMaxContext())) {
      throw std::length_error("Qwen verification exceeds a session context");
    }
  }
  std::vector<models::qwen::ContinuationWrite> writes(items.size());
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
  const auto scratch = arena_.GetScratchView(batch_size);
  const std::size_t hidden_size = config.hidden_size;
  const std::size_t vocab_size = config.vocab_size;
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
  auto pass = BatchFrame::Bind(coordinator, scratch, items, batch_size, true,
                               logits_buffer, feature_buffer);
  coordinator.arena_.runtime.Run(coordinator.programs_->batch->pass[1], &pass);
  auto* const d_out_tokens = scratch.decode.prompt_tokens.data();
  auto host_predictions = scratch.decode.host_predictions;
  HIP_CHECK(hipMemcpyAsync(host_predictions.data(), d_out_tokens,
                           batch_size * sizeof(tokenization::TokenId),
                           hipMemcpyDeviceToHost, arena_.stream));
  for (std::size_t index = 0; index < items.size(); ++index) {
    const auto& item = items[index];
    auto& executor = *item.executor;
    const std::size_t count = item.tokens.size() * vocab_size;
    const auto* logits =
        logits_buffer + std::size_t{pass.lanes[index].offset} * vocab_size;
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
        host_predictions.begin() + std::size_t{pass.lanes[index].offset},
        host_predictions.begin() + std::size_t{pass.lanes[index].offset} +
            item.tokens.size());
  }
  for (std::size_t i = 0; i < items.size(); ++i)
    writes[i].Commit(
        items[i].position + static_cast<std::uint32_t>(items[i].tokens.size()),
        false);
  return predictions;
}

}  // namespace gufo::hip
#endif  // defined(ENGINE_ENABLE_HIP)
