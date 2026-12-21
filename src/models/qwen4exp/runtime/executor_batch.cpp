#include <algorithm>
#include <array>
#include <limits>
#include <stdexcept>
#include <utility>

#include "src/core/text/batch_rows.hpp"
#include "src/kernels/rocm/moe/formats.hpp"
#include "src/kernels/rocm/recurrent/shape.hpp"
#include "src/models/qwen4exp/kernels/rocm/attention_launch.hpp"
#include "src/models/qwen4exp/mtp_policy.hpp"
#include "src/models/qwen4exp/runtime/batch_plan.hpp"
#include "src/models/qwen4exp/runtime/executor_internal.hpp"

namespace ggml = gufo::hip::ggml;
namespace gufo::models::qwen4exp::rocm {
namespace {

bool Fail(std::string* error, const std::string& message) {
  if (error != nullptr) {
    *error = message;
  }
  return false;
}

bool Check(hipError_t status, std::string* error) {
  return status == hipSuccess || Fail(error, std::string("batched forward: ") +
                                                 hipGetErrorString(status));
}

// A cancelled row stops touching its private state. Shared projections retain
// their row layout so cancellation cannot change a peer's arithmetic/order.
template<class Item>
bool AnyActive(std::span<const Item> items) {
  bool active = false;
  for (const auto& item : items)
    active |= item.session->CheckCancellation(nullptr);
  return active;
}

}  // namespace

struct Executor::BatchPlans {
  using Program = std::vector<core::plan::BoundLaunch>;
  struct Layer {
    std::vector<TermWeight> input_terms;
    Program inputs, finish[2];  // adapter terms; active batched recurrence
    Program moe[4];             // wide and supplied Q8 rows
    bool shared_gate{};
    ggml::PackedProjection shared_projection{};
    unsigned query_stride{};
    families::decoder::RecurrentInputs<Scratch> inputs_layout;
  };
  std::vector<Layer> layers;
  Program mtp_kv[2][2], mtp_store[2][2];  // prefill/index; index/sparse
  Program mtp_tail[2], mtp_single_tail, segment[2];
  decltype(KvarnQuantizers::groups) quantize_groups{};
  DeviceTensor kv_view;
  TermWeight kv_terms;
  std::size_t kv_basis{};
  bool mtp_cache_supported{}, gdn_supported{};
};

Executor::Scratch Executor::RowScratch(const Scratch& b,
                                       std::uint32_t offset) const {
  const Config& c = config();
  const std::size_t r = offset;
  auto s = b;
  s.tokens += r;
  s.res += r * c.HcDim();
  s.xn += r * c.HcDim();
  s.xn_half += r * c.HcDim();
  s.lo += r * c.hc_low_rank;
  s.hc_gate += r * c.HcDim();
  s.mixed += r * c.hidden_size;
  s.inject += r * c.hc_count * HcInjectParts(c.hidden_size);
  s.block_out += r * c.hidden_size;
  s.qkv += r * c.SsmConvChannels();
  s.z += r * c.SsmValueDim();
  s.qkvz += r * (c.SsmConvChannels() + c.SsmValueDim());
  s.alpha_beta += r * 2 * c.ssm_num_v_heads;
  const auto slice = [r](auto& slot, std::size_t width) {
    slot = families::decoder::RowOffset(slot, r, width);
  };
  s.RecurrentOutputs(c, slice);
  s.AttentionStage(c, mask_words_, slice);
  if (c.ple_layer >= 0) {
    s.ple_emb += r * c.PleEmbeddingDim();
    s.ple_rows += r * c.PleEmbeddingDim();
    s.ple_key += r * c.HcDim();
    s.ple_value += r * c.hidden_size;
    s.ple_query += r * c.HcDim();
    s.ple_gated += r * c.HcDim();
    s.ple_norm += r * c.HcDim();
    s.ple_conv += r * c.HcDim();
  }
  s.router += r * (c.num_experts + 1);
  s.ids += r * c.num_experts_used;
  s.weights += r * c.num_experts_used;
  s.ExpertStage(c, slice);
  s.SharedExpert(c, slice);
  if (has_mtp()) {
    s.mtp_h += r * c.HcDim();
    s.mtp_embd += r * c.hidden_size;
    // This allocation aliases qkvz, but has a different row stride.
    s.mtp_eproj += r * c.hidden_size;
    s.mtp_res += r * c.HcDim();
  }
  // Activation staging, attention partials and convolution staging have
  // one consumer at a time on stream_. They remain at the allocation base.
  return s;
}

bool Executor::AllocateBatch(std::string* error) {
  const Config& c = config();
  if (batch_logits_ == nullptr &&
      !Check(hip::AllocateDevice(
                 &batch_logits_,
                 static_cast<std::size_t>(kBatchSessions) *
                     std::min(kDecodeRows, options_.max_logit_rows) *
                     c.vocab_size * sizeof(float)),
             error))
    return false;
  if (const auto gathered = GatheredAttentionScratch();
      batch_attention_ == nullptr && gathered.rows) {
    if (!Check(hip::AllocateDevice(&batch_attention_, gathered.Bytes()), error))
      return false;
    batch_attention_lists_ =
        reinterpret_cast<std::uint32_t*>(batch_attention_ + gathered.partials);
    batch_attention_counts_ = batch_attention_lists_ + gathered.lists;
  }
  if (batch_controls_ == nullptr &&
      !Check(host_allocations_.Allocate(
                 &batch_controls_, kBatchSessions * sizeof(Session::Control)),
             error))
    return false;
  if (has_mtp() && batch_candidates_host_ == nullptr) {
    if (!Check(host_allocations_.Allocate(
                   &batch_candidates_host_,
                   kBatchSessions * sizeof(MtpCandidateLogits)),
               error))
      return false;
    for (std::uint32_t i = 0; i < kBatchSessions; ++i)
      std::construct_at(batch_candidates_host_ + i);
  }
  // MtpGreedyChain: one control and one draft token per session and depth.
  const std::size_t chain_slots =
      std::size_t{kBatchSessions} * options_.max_speculative;
  if (has_mtp() && chain_controls_ == nullptr &&
      !Check(host_allocations_.Allocate(&chain_controls_,
                                        chain_slots * sizeof(Session::Control)),
             error))
    return false;
  if (has_mtp() && chain_tokens_host_ == nullptr &&
      !Check(host_allocations_.Allocate(&chain_tokens_host_,
                                        chain_slots * sizeof(std::int32_t)),
             error))
    return false;
  // Mapped GDN descriptors of a multi-session batch (SubmitPackedTarget).
  if (lora_pass_.plans->batch->gdn_supported) {
    const std::size_t bytes =
        std::size_t{c.num_layers} * kBatchSessions * sizeof(GdnBatchItem);
    if ((batch_gdn_host_ == nullptr &&
         !Check(host_allocations_.Allocate(&batch_gdn_host_, bytes,
                                           hipHostMallocMapped),
                error)) ||
        (batch_gdn_ == nullptr &&
         !Check(hipHostGetDevicePointer(reinterpret_cast<void**>(&batch_gdn_),
                                        batch_gdn_host_, 0),
                error)))
      return false;
  }
  return true;
}

bool Executor::ReserveDecodeScratch(std::string* error) {
  const auto rows = max_copy_rows();
  if (AllocateBatch(error) &&
      (rows <= kWideSegmentRows ||
       EnsureWideSegments((rows + kWideSegmentRows - 1) / kWideSegmentRows - 1,
                          error)))
    return true;
  // The caller continues with lazy allocation; a failed allocation must not
  // leave a sticky error for the next launch check.
  (void)hipGetLastError();
  return false;
}

ConvertedRows Executor::CombineBatch(float* res, unsigned parts,
                                     const DeviceMixer* next,
                                     std::uint32_t rows) const {
  const auto& c = config();
  const auto* gamma = next ? next->norm.f32() : nullptr;
  if (gamma && BatchMixerPackedNorm(*next) && UnpaddedQ8(c.HcDim())) {
    if (rows <= kDecodeRows &&
        HcCombineQ8_1(res, s_.block_out, s_.inject, parts, gamma, s_.xn,
                      s_.xn_q8_1, rows, c.hidden_size, c.hc_count, c.rms_eps,
                      stream_)) {
      return {.q8 = s_.xn_q8_1};
    }
    const auto padded = (rows + kDecodeRows - 1) / kDecodeRows * kDecodeRows;
    if (rows > kDecodeRows &&
        ::gufo::hip::ggml::PackedRowsBytes(padded,
                                           static_cast<int>(c.HcDim())) <=
            Q8TiledBytes(scratch_rows_, model_->max_q8_cols()) &&
        HcCombineQ8_1(res, s_.block_out, s_.inject, parts, gamma, s_.xn,
                      s_.x_q8t, rows, c.hidden_size, c.hc_count, c.rms_eps,
                      stream_)) {
      return {.q8 = s_.x_q8t};
    }
  }
  HcCombine(res, s_.block_out, s_.inject, parts, gamma, s_.xn, rows,
            c.hidden_size, c.hc_count, c.rms_eps, stream_, true);
  return {};
}

struct Executor::BatchCall {
  Executor& e;
  const DeviceLayer& l;
  std::uint32_t rows;
  std::string* error;
  Session* session{};
  const Scratch* base{};
  const Scratch* tail{};
  std::span<const std::uint32_t> final_rows{};
  std::uint32_t layer{}, start{}, pool{}, max_tokens{}, active{};
  std::size_t sessions{};
  const std::uint32_t* position{};
  const std::uint32_t* first_block{};
  bool sparse{};
  unsigned inject_parts{1};
  ConvertedRows mixed{};
  /// The pass's gathered per-query rows (AttendSegment), or null.
  AttentionGather* gather{};

  const float* x{};
  float* out{};
  bool shared_fused{};
  bool routed_grouped{};
  ggml::PackedProjection shared_projection{};
  /// Row runs of the routed sum, each in its sessions' decode arithmetic
  /// (MoeSumJoinsMixer); empty: one contracted sum over every row.
  std::span<const MoeSumRun> sum_runs{};
  bool MoeLayer() {
    if (sum_runs.empty())
      return e.Moe(l, x, out, rows, error, false, false, nullptr, nullptr,
                   mixed);
    // The routed rows come back unsummed (a decode's deferred epilogue) and
    // Sum adds each session's rows in its own decode's arithmetic.
    MoeOutput produced{};
    if (!e.Moe(l, x, out, rows, error, false, true, nullptr, &produced, mixed))
      return false;
    if (produced.kind == MoeOutput::kVector)
      Sum();
    else if (produced.kind != MoeOutput::kBlock)
      return Fail(error, "batched MoE deferred rows the batch cannot sum");
    return true;
  }
  bool PackMoe() {
    if (!e.QuantizeBatch(x, rows, e.config().hidden_size, error))
      return false;
    mixed.q8 = e.s_.x_q8t;
    return true;
  }
  bool Router() {
    return e.DenseBatch(l.router, x, e.s_.router, rows, error, mixed);
  }
  void Select() {
    const auto& c = e.config();
    RouterTopK(e.s_.router, c.num_experts + 1, e.s_.ids, e.s_.weights, rows,
               c.num_experts, c.num_experts_used, e.stream_);
  }
  bool SharedQ8() {
    const auto& up = l.shexp_up;
    if (!shared_projection(up.data, l.shexp_gate.data, mixed.q8, e.s_.shexp_up,
                           up.rows, rows, up.cols, e.stream_))
      return Fail(error, "batched gated Q8 projection failed");
    return true;
  }
  template<bool Shared>
  bool ExpertSlabs() {
    const auto scratch = e.s_;
    // Slab selection narrows scratch pointers for this invocation only.
    struct Restore {
      Executor& e;
      const Scratch& s;
      ~Restore() { e.s_ = s; }
    } restore{e, scratch};
    for (unsigned first = 0; first < rows; first += kDecodeRows) {
      const auto n = std::min(kDecodeRows, rows - first);
      e.s_ = e.RowScratch(scratch, first);
      const LoraRowScope scope(e, first);
      if constexpr (Shared) {
        const auto& up = l.shexp_up;
        if (e.GatedDense({e.stream_, e.exl3_}, up, l.shexp_gate,
                         x + std::size_t{first} * up.cols,
                         scratch.shexp_up + std::size_t{first} * up.rows, n,
                         nullptr, error, shared_fused) == GatedRows::kFailed)
          return false;
      } else {
        const auto offset = std::size_t{first} * e.config().hidden_size;
        if (!e.MoeExperts(l, x + offset, out + offset, n, error))
          return false;
      }
    }
    return true;
  }
  bool SharedDown() {
    return e.DenseBatch(l.shexp_down, e.s_.shexp_up, e.s_.shexp_out, rows,
                        error);
  }
  template<bool Down>
  bool ExpertProject() {
    const auto& c = e.config();
    auto map =
        ggml::ExpertRows(rows, c.num_experts, c.num_experts_used, e.s_.ids);
    map.input_divisor = Down ? 1 : map.used;
    const auto& w = Down ? l.ffn_down_exps : l.ffn_gate_exps;
    const bool can_group = rows > kDecodeRows && rows <= e.scratch_rows_ &&
                           e.s_.rows_slot && e.s_.rows_token &&
                           e.s_.routed_bounds;
    const auto ensure_grouped = [&]() -> bool {
      if (routed_grouped)
        return true;
      if (!Check(ggml::GroupRows(e.s_.ids, e.s_.rows_token, e.s_.rows_slot,
                                 e.s_.routed_bounds, rows, c.num_experts,
                                 c.num_experts_used, c.num_experts_used, 1, 1,
                                 e.stream_),
                 error))
        return false;
      routed_grouped = true;
      return true;
    };
    if constexpr (Down) {
      const unsigned slots = map.pairs;
      const unsigned padded =
          (slots + kDecodeRows - 1) / kDecodeRows * kDecodeRows;
      if (can_group && ggml::PackRowsShape(slots) &&
          ggml::PackedExpertDownShape(w.type, w.cols, slots) &&
          ggml::PackedRowsBytes(padded, w.cols) <=
              Q8TiledBytes(e.scratch_rows_, e.model_->max_q8_cols())) {
        if (!ensure_grouped())
          return false;
        if (!e.QuantizeBatch(e.s_.gate_e, slots, w.cols, error))
          return false;
        map.source = e.s_.rows_slot;
        map.destination = e.s_.rows_slot;
        map.offsets = e.s_.routed_bounds;
        return ggml::ProjectIndexed(w.type, w.data, nullptr, e.s_.x_q8t,
                                    e.s_.down_e, nullptr, w.rows, w.cols, map,
                                    ggml::Input::kPackedQ8, e.stream_,
                                    e.compute_units_) ||
               Fail(error, "batched routed down failed");
      }
    }
    const bool packed = !Down && mixed.q8 != nullptr;
    if constexpr (!Down) {
      if (can_group && packed) {
        if (!ensure_grouped())
          return false;
        map.source = e.s_.rows_token;
        map.destination = e.s_.rows_slot;
        map.offsets = e.s_.routed_bounds;
      }
    }
    return ggml::ProjectIndexed(
               w.type, w.data, Down ? nullptr : l.ffn_up_exps.data,
               Down ? static_cast<const void*>(e.s_.gate_e)
                    : (packed ? mixed.q8 : static_cast<const void*>(x)),
               Down ? e.s_.down_e : e.s_.gate_e, nullptr,
               Down ? c.hidden_size : c.expert_ff,
               Down ? c.expert_ff : c.hidden_size, map,
               packed ? ggml::Input::kPackedQ8 : ggml::Input::kF32, e.stream_,
               e.compute_units_) ||
           Fail(error, Down ? "batched routed down failed"
                            : "batched routed gate failed");
  }
  void SumRun(MoeSumRun run) {
    const auto& c = e.config();
    const std::size_t used = c.num_experts_used, hidden = c.hidden_size;
    (run.rounded ? MoeEpilogueRounded : MoeEpilogue)(
        e.s_.down_e + run.first * used * hidden,
        e.s_.weights + run.first * used, e.s_.shexp_out + run.first * hidden,
        e.s_.router + run.first * (c.num_experts + 1) + c.num_experts,
        c.num_experts + 1, out + run.first * hidden, run.count, used, hidden,
        e.stream_);
  }
  void Sum() {
    if (sum_runs.empty())
      SumRun({0, rows, false});
    for (const auto run : sum_runs)
      SumRun(run);
  }

  template<auto W, auto Y>
  bool Project() {
    return e.DenseBatchImpl(l.*W, e.s_.mixed, e.s_.*Y, rows, error, mixed);
  }
  bool AlphaBeta() {
    return e.AlphaBetaRows(l, e.s_.mixed, e.s_.alpha_beta, rows, error, mixed);
  }
  template<auto W, auto Y>
  bool ProjectHooked() {
    return e.DenseBatch(l.*W, e.s_.mixed, e.s_.*Y, rows, error, mixed);
  }
  bool GroupGdn() {
    return e.Exl3GroupImpl({&l.ssm_qkv, &l.ssm_gate}, {e.s_.qkv, e.s_.z},
                           e.s_.mixed, rows, error, 0, nullptr);
  }
  bool GroupAttention() {
    return e.Exl3Group({&l.attn_q, &l.attn_k, &l.attn_v},
                       {e.s_.qg, e.s_.k, e.s_.v}, e.s_.mixed, rows, error);
  }
  template<bool Packed>
  bool GdnTerms() {
    return e.ProjectionTerms(
        e.stream_, e.InputTermWeights(l),
        {Packed ? e.s_.qkvz : nullptr, Packed ? nullptr : e.s_.qkv,
         Packed ? nullptr : e.s_.z, e.s_.alpha_beta},
        e.s_.mixed, rows, error);
  }
  bool AttentionTerms() {
    return e.ProjectionTerms(e.stream_, e.InputTermWeights(l),
                             {e.s_.qg, e.s_.k, e.s_.v}, e.s_.mixed, rows,
                             error);
  }

  bool ProjectKvView() {
    return e.DenseBatchImpl(e.lora_pass_.plans->batch->kv_view, e.s_.mixed,
                            e.s_.qg, rows, error, mixed);
  }
  bool KvTerms() {
    const auto width = e.lora_pass_.plans->batch->kv_view.rows;
    return e.ProjectionTerms(e.stream_,
                             {&e.lora_pass_.plans->batch->kv_terms, 1},
                             {e.s_.qg}, e.s_.mixed, rows, error, {}, 0, width,
                             2 * e.config().AttentionQDim(), width);
  }
  bool GroupKv() {
    return e.Exl3Group({&l.attn_k, &l.attn_v}, {e.s_.k, e.s_.v}, e.s_.mixed,
                       rows, error, e.lora_pass_.plans->batch->kv_basis);
  }
  template<auto W, auto Y>
  bool ProjectOne() {
    return e.Dense({e.stream_, e.exl3_, nullptr, mixed}, l.*W, e.s_.mixed,
                   e.s_.*Y, rows, error);
  }
  void PrepareSeparate() {
    const Config& c = e.config();
    PrepareAttentionKv(
        e.s_.k, e.s_.v, l.attn_k_norm.f32(), session->mtp_.k_cache,
        session->mtp_.v_cache, rows, c.num_kv_heads, c.head_dim, c.rotary_dim,
        &session->control_->mtp_position, c.rope_theta, c.rms_eps, e.stream_,
        session->vision_input_.rope(), e.yarn_, session->mtp_.kv_blocks);
  }
  bool PreparePacked() {
    const Config& c = e.config();
    return PrepareAttention(e.s_.qg, 2 * c.AttentionKvDim(), nullptr,
                            l.attn_k_norm.f32(), nullptr, nullptr,
                            session->mtp_.k_cache, session->mtp_.v_cache, rows,
                            0, c.num_kv_heads, c.head_dim, c.rotary_dim,
                            &session->control_->mtp_position, c.rope_theta,
                            c.rms_eps, e.stream_, session->vision_input_.rope(),
                            false, e.yarn_, session->mtp_.kv_blocks) ||
           Fail(error, "MTP cache projection failed");
  }
  void StoreIndex() {
    StoreRows(e.s_.ik, session->mtp_.index_k, rows, e.config().indexer_head_dim,
              &session->control_->mtp_position, session->index_capacity_,
              e.stream_);
  }
  void PoolIndex() {
    const Config& c = e.config();
    PoolIndexerBlocks(
        session->mtp_.index_k, l.indexer_k_norm.f32(), session->mtp_.block_k,
        &session->control_->mtp_blocks, &session->control_->mtp_position, rows,
        pool, c.compress_ratio, c.indexer_head_dim, c.rotary_dim, c.rope_theta,
        c.rms_eps, session->index_capacity_, e.stream_,
        session->vision_input_.rope(), e.yarn_, session->mtp_.kv_blocks);
  }
  bool Compact() {
    const Config& c = e.config();
    // Copy downwards. A later session's final row is above this destination.
    for (std::size_t i = 0; i < final_rows.size(); ++i) {
      const auto r = final_rows[i];
      const auto copy = [&](float* dst, const float* src, std::size_t width) {
        return dst + i * width == src + r * width ||
               Check(hipMemcpyAsync(dst + i * width, src + r * width,
                                    width * sizeof(float),
                                    hipMemcpyDeviceToDevice, e.stream_),
                     error);
      };
      if (!copy(tail->mtp_res, base->mtp_res, c.HcDim()) ||
          !copy(tail->ctx, base->ctx, c.AttentionQDim()) ||
          !copy(tail->inject, base->inject, c.hc_count * inject_parts))
        return false;
    }
    return true;
  }
  bool ProjectTail() {
    e.s_ = *tail;
    return e.DenseBatch(l.attn_out, tail->ctx, tail->block_out, rows, error);
  }
  bool ProjectSingleTail() {
    return e.Dense({e.stream_, e.exl3_}, l.attn_out, e.s_.ctx, e.s_.block_out,
                   rows, error);
  }
  bool AttendSegment() {
    return e.Attention(l, session->attention_[layer], e.s_.mixed,
                       e.s_.block_out, rows, position, first_block, start, pool,
                       session->max_context_, sparse, error, false, true, false,
                       0, nullptr, {}, gather);
  }
  void FinishGroup() {
    const auto& attention = session->attention_[layer];
    e.lora_pass_.plans->batch->quantize_groups(
        attention.kvarn_k, attention.kvarn_v, 0, attention.kvarn_records, 0,
        attention.kv_blocks, e.config().num_kv_heads, 1,
        ((start + rows) >> hip::kKvarnGroupShift) - 1, 1, e.stream_,
        kKvarnRingRows);
  }
  bool Recurrence() {
    const Config& c = e.config();
    const auto& layout = e.lora_pass_.plans->batch->layers[layer];
    return GatedDeltaNetBatch(
               e.batch_gdn_ + layer * kBatchSessions, sessions, max_tokens,
               active, layout.inputs_layout.columns.first_stride,
               layout.inputs_layout.columns.second_stride, l.ssm_conv1d.f32(),
               l.ssm_a.f32(), l.ssm_dt.f32(), l.ssm_norm.f32(),
               c.ssm_num_k_heads, c.ssm_num_v_heads, c.ssm_head_dim, c.rms_eps,
               e.stream_, e.format_.stable_conv, e.options_.recurrent_state) ||
           Fail(error, "batched GatedDeltaNet launch failed");
  }
  template<auto W, auto X>
  bool ProjectOutput() {
    e.s_ = *base;
    return e.DenseBatch(l.*W, base->*X, base->block_out, rows, error);
  }
};

std::span<const Executor::TermWeight> Executor::InputTermWeights(
    const DeviceLayer& l) const {
  return lora_pass_.plans->batch->layers[LayerIndex(l)].input_terms;
}

void Executor::PrepareBatchPlans() {
  using namespace core::plan;
  using B = BatchCall;
  auto cache = std::make_shared<BatchPlans>();
  const auto& c = config();
  if (options_.kvarn)
    cache->quantize_groups =
        ResolveKvarnQuantizers(options_.kvarn_bits, c.head_dim).groups;
  cache->gdn_supported =
      hip::recurrent::ResidentDeltaShape(c.ssm_head_dim, c.ssm_head_dim) &&
      c.ssm_conv_kernel == kSsmConvTaps;
  const auto add_layer = [&](const DeviceLayer& l,
                             families::decoder::Mixer mixer) {
    BatchPlans::Layer plans;
    const auto terms = ResidentTerms(l);
    plans.shared_gate = !(terms & route::kSharedGateTerms);
    const auto bind = [&](route::BatchInputLayout inputs, bool packed,
                          bool grouped, bool input_terms, Buffer input,
                          KernelTable table) {
      plans.inputs = BuildPlan(
          route::BatchInputs(packed, grouped, inputs, input_terms), table);
      const Buffer output{"block_out"};
      for (bool flag : {false, true}) {
        LaunchList finish{{input}, {output}, {}};
        if (flag && table.contains("recurrence")) {
          finish.inputs = {{"gdn_items", 0, Format::kBytes}};
          finish.Add("recurrence", finish.inputs, {input});
        }
        finish.Add("output", {input}, {output});
        plans.finish[flag] = BuildPlan(std::move(finish), table);
      }
    };
    const auto attention = [&] {
      const bool packed = !l.attn_qkv.empty(),
                 grouped = l.attn_q.has_descriptor();
      plans.input_terms = {BindTermWeight(l.attn_q), BindTermWeight(l.attn_k),
                           BindTermWeight(l.attn_v)};
      plans.query_stride =
          2 * c.AttentionQDim() + (packed ? 2 * c.AttentionKvDim() : 0);
      bind(route::kAttentionInputs, packed, grouped,
           !packed && !grouped && (terms & route::kQkvTerms), {"ctx"},
           {{"packed",
             FamilyKernel<
                 &B::ProjectHooked<&DeviceLayer::attn_qkv, &Scratch::qg>>},
            {"grouped", FamilyKernel<&B::GroupAttention>},
            {"first",
             FamilyKernel<&B::Project<&DeviceLayer::attn_q, &Scratch::qg>>},
            {"second",
             FamilyKernel<&B::Project<&DeviceLayer::attn_k, &Scratch::k>>},
            {"value",
             FamilyKernel<&B::Project<&DeviceLayer::attn_v, &Scratch::v>>},
            {"terms", FamilyKernel<&B::AttentionTerms>},
            {"output",
             FamilyKernel<
                 &B::ProjectOutput<&DeviceLayer::attn_out, &Scratch::ctx>>}});
    };
    const auto recurrent = [&] {
      const bool packed = !l.ssm_in.empty();
      plans.input_terms = {BindTermWeight(l.ssm_in), BindTermWeight(l.ssm_qkv),
                           BindTermWeight(l.ssm_gate),
                           BindTermWeight(l.ssm_alpha_beta)};
      plans.query_stride = 2 * c.AttentionQDim() + 2 * c.AttentionKvDim();
      plans.inputs_layout = BindRecurrentInputs(l);
      bind(route::kRecurrentInputs, packed, l.ssm_qkv.has_descriptor(),
           terms & (route::kSsmInputTerms | route::kAlphaTerms), {"gdn"},
           {{"packed",
             FamilyKernel<&B::Project<&DeviceLayer::ssm_in, &Scratch::qkvz>>},
            {"grouped", FamilyKernel<&B::GroupGdn>},
            {"first",
             FamilyKernel<&B::Project<&DeviceLayer::ssm_qkv, &Scratch::qkv>>},
            {"second",
             FamilyKernel<&B::Project<&DeviceLayer::ssm_gate, &Scratch::z>>},
            {"alpha_beta", FamilyKernel<&B::AlphaBeta>},
            {"terms", packed ? FamilyKernel<&B::GdnTerms<true>>
                             : FamilyKernel<&B::GdnTerms<false>>},
            {"recurrence", FamilyKernel<&B::Recurrence>},
            {"output", FamilyKernel<&B::ProjectOutput<&DeviceLayer::ssm_out,
                                                      &Scratch::gdn_out>>}});
    };
    mixer.Select(attention, recurrent);
    const KernelTable moe_kernels{
        {"layer", FamilyKernel<&B::MoeLayer>},
        {"router", FamilyKernel<&B::Router>},
        {"pack", FamilyKernel<&B::PackMoe>},
        {"select", FamilyKernel<&B::Select>},
        {"shared_q8", FamilyKernel<&B::SharedQ8>},
        {"shared_gate", FamilyKernel<&B::ExpertSlabs<true>>},
        {"shared_down", FamilyKernel<&B::SharedDown>},
        {"routed_gate", FamilyKernel<&B::ExpertProject<false>>},
        {"routed_down", FamilyKernel<&B::ExpertProject<true>>},
        {"sum", FamilyKernel<&B::Sum>},
        {"expert_slabs", FamilyKernel<&B::ExpertSlabs<false>>}};
    namespace moe = hip::moe;
    const auto shared = moe::DescribeBank(l.shexp_up);
    if (shared.format &&
        moe::PairedBank(shared, moe::DescribeBank(l.shexp_gate)))
      plans.shared_projection = ggml::ResolvePackedProjection(
          ggml::PackedOp::kGated, *shared.format, shared.cols);
    const bool tiled_pair =
        moe::Supports(moe::kTiledPair, moe::DescribeBank(l.ffn_gate_exps)) &&
        moe::Supports(moe::kTiledPair, moe::DescribeBank(l.ffn_up_exps));
    const bool packed_router = ActivationStorage(l.router).packed_rows;
    const bool paired = tiled_pair && !(terms & route::kExpertTerms);
    for (unsigned key = 0; key < std::size(plans.moe); ++key) {
      const bool serial = l.ffn_gate_exps.has_descriptor() || !(key & 1);
      const bool gated = plans.shared_projection && plans.shared_gate;
      plans.moe[key] = BuildPlan(
          route::BatchMoe(serial, gated, paired, key & 2, packed_router),
          moe_kernels);
    }
    cache->layers.push_back(std::move(plans));
  };
  for (const auto block : c.Decoder().Layers())
    add_layer(model_->layers()[block.ordinal], block.mixer);
  const KernelTable seg_table{{"attention", FamilyKernel<&B::AttendSegment>},
                              {"quantize", FamilyKernel<&B::FinishGroup>}};
  const Buffer mixed{"mixed"}, ctx{"ctx"}, kv{"kv", 0, Format::kF16},
      records{"records", 0, Format::kBytes};
  for (bool finish : {false, true}) {
    LaunchList list{{mixed, kv},
                    {ctx},
                    {{"attention", Shape::PassRows(), {mixed, kv}, {ctx, kv}}}};
    if (finish) {
      list.launches.push_back({"quantize", Shape::PassRows(), {kv}, {records}});
      list.outputs.push_back(records);
    }
    cache->segment[finish] = BuildPlan(std::move(list), seg_table);
  }
  if (model_->has_mtp()) {
    const auto& l = model_->mtp();
    add_layer(l, {false});
    const bool packed = !l.attn_qkv.empty();
    const bool descriptor_kv =
        l.attn_k.has_descriptor() && l.attn_v.has_descriptor();
    cache->mtp_cache_supported = packed || descriptor_kv;
    if (packed) {
      cache->kv_terms = BindTermWeight(l.attn_qkv);
      auto& kv_view = cache->kv_view;
      kv_view = l.attn_qkv;
      const TensorRef layout{.type = kv_view.type, .cols = kv_view.cols};
      kv_view.data =
          static_cast<std::uint8_t*>(kv_view.data) +
          std::size_t{2} * config().AttentionQDim() * layout.RowBytes();
      kv_view.rows = 2 * config().AttentionKvDim();
    }
    if (descriptor_kv)
      cache->kv_basis =
          std::size_t{l.attn_q.rows} + l.attn_k.rows + l.attn_v.rows;
    const bool split = !packed && descriptor_kv &&
                       !Exl3FastGroup({&l.attn_q, &l.attn_k, &l.attn_v});
    const KernelTable table{
        {"kv_view", FamilyKernel<&B::ProjectKvView>},
        {"kv_terms", FamilyKernel<&B::KvTerms>},
        {"key",
         FamilyKernel<&B::ProjectOne<&DeviceLayer::attn_k, &Scratch::k>>},
        {"value",
         FamilyKernel<&B::ProjectOne<&DeviceLayer::attn_v, &Scratch::v>>},
        {"group_kv", FamilyKernel<&B::GroupKv>},
        {"index",
         FamilyKernel<
             &B::ProjectHooked<&DeviceLayer::indexer_k, &Scratch::ik>>},
        {"prepare_packed", FamilyKernel<&B::PreparePacked>},
        {"prepare_separate", FamilyKernel<&B::PrepareSeparate>},
        {"store", FamilyKernel<&B::StoreIndex>},
        {"pool", FamilyKernel<&B::PoolIndex>},
        {"compact", FamilyKernel<&B::Compact>},
        {"tail", FamilyKernel<&B::ProjectTail>},
        {"single_tail", FamilyKernel<&B::ProjectSingleTail>}};
    const Buffer k{"k"}, v{"v"}, stack{"packed_kv"}, ik{"index_key"},
        out{"block_out"};
    for (bool phase : {false, true}) {
      for (bool index : {false, true}) {
        LaunchList list{
            {mixed},
            packed ? std::vector<Buffer>{stack} : std::vector<Buffer>{k, v},
            {}};
        if (packed) {
          list.launches.push_back(
              {"kv_view", Shape::PassRows(), {mixed}, {stack}});
          if (!cache->kv_terms.parts.empty())
            adapt::AppendAddTerm(
                list, adapt::AddTerm::kLora,
                {"kv_terms", Shape::PassRows(), {mixed, stack}, {stack}});
        } else if (!phase && split) {
          list.launches.push_back({"key", Shape::PassRows(), {mixed}, {k}});
          list.launches.push_back({"value", Shape::PassRows(), {mixed}, {v}});
        } else
          list.launches.push_back(
              {"group_kv", Shape::PassRows(), {mixed}, {k, v}});
        if (index) {
          list.launches.push_back({"index", Shape::PassRows(), {mixed}, {ik}});
          list.outputs.push_back(ik);
        }
        cache->mtp_kv[phase][index] = BuildPlan(std::move(list), table);
      }
    }
    for (bool index : {false, true})
      for (bool sparse : {false, true})
        cache->mtp_store[index][sparse] =
            BuildPlan(route::MtpCacheStores(packed, index, sparse), table);
    for (bool compact : {false, true}) {
      const Buffer res{"mtp_res"}, inject{"inject"};
      LaunchList list{{ctx, res, inject}, {out}, {}};
      if (compact)
        list.launches.push_back(
            {"compact", Shape::PassRows(), list.inputs, list.inputs});
      list.launches.push_back({"tail", Shape::PassRows(), {ctx}, {out}});
      cache->mtp_tail[compact] = BuildPlan(std::move(list), table);
    }
    cache->mtp_single_tail = BuildPlan(
        {{ctx}, {out}, {{"single_tail", Shape::PassRows(), {ctx}, {out}}}},
        table);
  }
  PrepareDensePlans(&cache->kv_view);
  plans_.batch = std::move(cache);
}

bool Executor::MtpCacheSupported() const {
  return lora_pass_.plans->batch->mtp_cache_supported;
}

bool Executor::MtpKvProjection(const DeviceLayer& l, std::uint32_t rows,
                               bool project_index, std::string* error,
                               ConvertedRows mixed) {
  BatchCall call{*this, l, rows, error};
  call.mixed = mixed;
  return RunLayerPlan(
      lora_pass_.plans->batch->mtp_kv[prefill_phase][project_index], &call,
      error);
}

bool Executor::StoreMtpCacheRows(const DeviceLayer& l, Session& session,
                                 std::uint32_t rows, std::uint32_t pos,
                                 std::uint32_t pool, bool project_index,
                                 std::string* error) {
  BatchCall call{*this, l, rows, error};
  call.session = &session;
  call.pool = pool;
  return RunLayerPlan(
      lora_pass_.plans->batch
          ->mtp_store[project_index][hip::attention::SparseSelection(
              pos + rows, config().indexer_top_k)],
      &call, error);
}

bool Executor::ProjectMtpTail(const DeviceLayer& l, std::uint32_t rows,
                              std::string* error) {
  BatchCall call{*this, l, rows, error};
  return RunLayerPlan(lora_pass_.plans->batch->mtp_single_tail, &call, error);
}

struct Executor::MtpBatchPass {
  Executor& e;
  std::span<const MtpBatchItem> items;
  std::span<const unsigned> offsets, final_rows;
  std::span<LoraPassSpan> lora_spans;
  std::span<core::plan::AppendReceipt> writes;
  const Scratch& base;
  unsigned rows;
  bool cache_only;
  std::string* error;
  /// One input token per item already on the device, or null for the
  /// tokens staged in tokens_host_.
  const std::int32_t* device_tokens;
  /// Each item's staged control (BeginMtpCohort).
  const Session::Control* controls;
  const Config& c = e.config();
  const DeviceLayer& l = e.model_->mtp();
  Scratch& s_ = e.s_;
  HcMixed mixed{};
  bool compact_tail = rows > kDecodeRows&& rows % kDecodeRows != 1;
  unsigned tail_rows =
      compact_tail ? static_cast<unsigned>(items.size()) : rows;
  Scratch tail = base;
  std::optional<LoraPassScope> lora_tail;
  bool embedding() {
    if (!Check(device_tokens != nullptr
                   ? hipMemcpyAsync(base.tokens, device_tokens,
                                    rows * sizeof(std::int32_t),
                                    hipMemcpyDeviceToDevice, e.stream_)
                   : hipMemcpyAsync(base.tokens, e.tokens_host_,
                                    rows * sizeof(std::int32_t),
                                    hipMemcpyHostToDevice, e.stream_),
               error))
      return false;
    e.EmbedMtpRows(rows);
    return true;
  }
  bool hidden() {
    for (std::size_t i = 0; i < items.size(); ++i) {
      auto& session = *items[i].session;
      const auto n = static_cast<std::uint32_t>(items[i].tokens.size());
      s_ = e.RowScratch(base, offsets[i]);
      if (!Check(hipMemcpyAsync(session.control_, controls + i,
                                sizeof(Session::Control), hipMemcpyHostToDevice,
                                e.stream_),
                 error))
        return false;
      MtpHidden(session.mtp_.target_hidden, session.mtp_.h,
                &session.control_->hidden_row, s_.mtp_h, n, c.HcDim(),
                e.stream_);
    }
    RmsNormRows(base.mtp_h, l.nextn_hnorm.f32(), base.mtp_h, rows, c.HcDim(), 1,
                c.rms_eps, e.stream_);
    s_ = base;
    return true;
  }
  bool project() { return e.ProjectMtpRows(rows, error); }
  bool mix() {
    if (!e.HcMixBatch(l.hc_attn, base.mtp_res, false, base.mixed,
                      cache_only ? nullptr : base.inject, rows, error, {},
                      &mixed))
      return false;
    return e.ProjectBatchInputs(l, rows, error, cache_only, mixed);
  }
  bool cache() {
    for (std::size_t i = 0; i < items.size(); ++i) {
      auto& session = *items[i].session;
      if (!session.CheckCancellation(nullptr))
        continue;
      if (e.diagnostics_active_)
        e.cycle_diagnostics_.cache_only_rows += items[i].tokens.size();
      if (!writes[i].BeginWrite())
        return Fail(error, "stale draft cache write");
      session.mtp_.residual_valid = false;
      const auto n = static_cast<std::uint32_t>(items[i].tokens.size());
      auto view = e.RowScratch(base, offsets[i]);
      // Packed K/V has a narrower row stride than the full Q/gate/K/V
      // scratch; separate EXL3 K/V already use e.RowScratch's strides.
      view.qg = base.qg + std::size_t{offsets[i]} * 2 * c.AttentionKvDim();
      s_ = view;
      const auto pos = session.mtp_.position;
      if (!e.StoreMtpCacheRows(
              l, session, n, pos,
              PooledBlocksAt(c, pos + n, session.mtp_.blocks).pool, false,
              error))
        return false;
    }
    return true;
  }
  bool attention() {
    for (std::size_t i = 0; i < items.size(); ++i) {
      auto& session = *items[i].session;
      const auto n = static_cast<std::uint32_t>(items[i].tokens.size());
      auto view = e.RowScratch(base, offsets[i]);
      view.qg =
          base.qg + std::size_t{offsets[i]} *
                        e.lora_pass_.plans->batch->layers.back().query_stride;
      s_ = view;
      if (!session.CheckCancellation(nullptr)) {
        if (!Check(hipMemsetAsync(
                       s_.ctx, 0,
                       std::size_t{n} * c.AttentionQDim() * sizeof(float),
                       e.stream_),
                   error))
          return false;
        continue;
      }
      if (!writes[i].BeginWrite())
        return Fail(error, "stale draft cache write");
      session.mtp_.residual_valid = false;
      const LoraPassScope lora_session(e, session);
      Session::AttentionState attention;
      attention.rope = session.vision_input_.rope();
      attention.k_cache = session.mtp_.k_cache;
      attention.v_cache = session.mtp_.v_cache;
      attention.index_k = session.mtp_.index_k;
      attention.index_capacity = session.index_capacity_;
      attention.block_k = session.mtp_.block_k;
      attention.kv_blocks = session.mtp_.kv_blocks;
      const auto pooled =
          PooledBlocksAt(c, session.mtp_.position + n, session.mtp_.blocks);
      const bool sparse = pooled.sparse;
      const auto pool = pooled.pool;
      if (!e.Attention(l, attention, s_.mixed, s_.block_out, n,
                       &session.control_->mtp_position,
                       &session.control_->mtp_blocks, session.mtp_.position,
                       pool, session.max_context_, sparse, error, false, true,
                       false))
        return false;
    }
    return true;
  }
  bool prepare_tail() {
    if (compact_tail) {
      tail.mtp_res = base.res;
      tail.ctx = base.qg;
      for (std::size_t i = 0; i < items.size(); ++i)
        lora_spans[i].end_row = static_cast<std::uint32_t>(i + 1);
      lora_tail.emplace(e, std::span(lora_spans.data(), items.size()),
                        BatchHasBodyTerms(items));
    }
    BatchCall call{e, l, tail_rows, error};
    call.base = &base;
    call.tail = &tail;
    call.inject_parts = mixed.inject_parts;
    call.final_rows = std::span(final_rows).first(items.size());
    return e.RunLayerPlan(e.lora_pass_.plans->batch->mtp_tail[compact_tail],
                          &call, error);
  }
  bool ffn_mix() {
    auto xn_input =
        e.CombineBatch(tail.mtp_res, mixed.inject_parts, &l.hc_ffn, tail_rows);
    return e.HcMixBatch(l.hc_ffn, tail.mtp_res, true, tail.mixed, tail.inject,
                        tail_rows, error, xn_input, &mixed);
  }
  bool experts() {
    if (!AnyActive(items))
      return true;
    if (!e.MoeBatch(l, tail.mixed, tail.block_out, tail_rows, error, mixed))
      return false;
    e.CombineBatch(tail.mtp_res, mixed.inject_parts, nullptr, tail_rows);
    return true;
  }
  bool carry() {
    for (std::size_t i = 0; i < items.size(); ++i) {
      if (!items[i].session->CheckCancellation(nullptr) || items[i].kv_only)
        continue;
      if (!Check(
              hipMemcpyAsync(
                  items[i].session->mtp_.h,
                  tail.mtp_res + (compact_tail ? i : final_rows[i]) * c.HcDim(),
                  c.HcDim() * sizeof(float), hipMemcpyDeviceToDevice,
                  e.stream_),
              error))
        return false;
    }
    return true;
  }
};
struct Executor::MtpHeadPass {
  static_assert(kMtpDraftExtraRows <= 1024, "GatherDraftLogits is one block");
  Executor& e;
  std::span<const MtpHeadItem> items;
  const Scratch& base;
  std::span<const unsigned> slot;
  unsigned subset_rows;
  std::string* error;
  /// Host destination of each item's greedy token (mtp_token_host_, or a
  /// depth's row of chain_tokens_host_).
  std::int32_t* token_host;
  const unsigned n = items.size();
  const DeviceTensor& full_head = e.model_->output();
  const DeviceTensor& prefix_head = e.model_->draft_output();
  const DeviceMixer& head = e.model_->mtp().nextn_head;
  const std::size_t prefix = prefix_head.rows, vocab = full_head.rows,
                    kSmall = prefix + kMtpDraftExtraRows;
  bool mixed = subset_rows != 0 && subset_rows != n;
  Scratch& s_ = e.s_;
  HcMixed head_input{};
  bool active{};
  unsigned rows_of(std::uint32_t i) {
    return static_cast<std::uint32_t>(
        slot[i] < subset_rows ? kSmall : e.config().GenerationVocabSize());
  }
  float* logits_of(std::uint32_t i) {
    if (mixed)
      return e.batch_logits_ + slot[i] * vocab;
    return slot[i] < subset_rows ? e.batch_logits_ + slot[i] * kSmall
                                 : e.batch_logits_ + subset_rows * kSmall +
                                       (slot[i] - subset_rows) * vocab;
  }
  bool Q4kDraftRow(const MtpHeadItem& item) {
    return e.model_->has_draft_copy() && item.output.token == nullptr;
  }
  void norm() {
    for (std::uint32_t i = 0; i < n; ++i) {
      RmsNormRows(items[i].session->mtp_.h, head.norm.f32(),
                  base.xn + std::size_t{slot[i]} * e.config().HcDim(), 1,
                  e.config().HcDim(), e.config().hc_count, e.config().rms_eps,
                  e.stream_);
    }
    s_ = base;
  }
  bool mix() {
    if (!e.HcMixBatch(head, nullptr, true, base.mixed, nullptr, n, error, {},
                      &head_input))
      return false;
    active = AnyActive(items);
    return true;
  }
  bool mixed_head() {
    if (!active)
      return true;

    if (!e.DenseBatch(full_head, base.mixed, e.batch_logits_, n, error,
                      head_input))
      return false;
    for (std::uint32_t i = 0; i < n; ++i) {
      if (slot[i] >= subset_rows)
        continue;
      GatherDraftLogits(logits_of(i), items[i].session->mtp_.draft_ids,
                        static_cast<std::uint32_t>(prefix), kMtpDraftExtraRows,
                        e.stream_);
      // A sampled row scores its prefix from the 4-bit copy, as it would
      // alone, so seeded output does not depend on batch occupancy.
      if (Q4kDraftRow(items[i]) &&
          !e.ProjectDraftCopy(
              base.mixed + std::size_t{slot[i]} * e.config().hidden_size,
              logits_of(i), error))
        return false;
    }
    return true;
  }
  bool subset_exl3() {
    if (!active)
      return true;

    for (std::uint32_t i = 0; i < n; ++i)
      if (!e.DraftLogits(
              *items[i].session,
              base.mixed + std::size_t{slot[i]} * e.config().hidden_size,
              logits_of(i), error, Q4kDraftRow(items[i])))
        return false;
    return true;
  }
  bool subset() {
    if (!active)
      return true;

    float* staged = e.batch_logits_ + kBatchSessions * vocab -
                    std::size_t{subset_rows} * prefix;
    // A Q8_0 head's rows read its copy in one launch (each row's logits
    // are its isolated e.ProjectDraftCopy's: a batch member matches its
    // isolated session), else the head's own prefix rows. Five to eight
    // rows run as two 4-token planes of the copy.
    if (!(e.model_->has_draft_copy()
              ? e.ProjectDraftCopy(base.mixed, staged, error, subset_rows)
              : e.DenseBatch(prefix_head, base.mixed, staged, subset_rows,
                             error, head_input)) ||
        !Check(
            hipMemcpy2DAsync(e.batch_logits_, kSmall * sizeof(float), staged,
                             prefix * sizeof(float), prefix * sizeof(float),
                             subset_rows, hipMemcpyDeviceToDevice, e.stream_),
            error))
      return false;
    for (std::uint32_t i = 0; i < n; ++i) {
      if (slot[i] >= subset_rows)
        continue;
      const Session& session = *items[i].session;
      const auto* packed = static_cast<const std::uint8_t*>(head_input.q8);
      const auto* row = packed ? packed + ::gufo::hip::ggml::PackedRowsBytes(
                                              slot[i], full_head.cols)
                               : nullptr;
      if (!e.Dense({.stream = e.stream_,
                    .scratch = e.exl3_,
                    .input = {.q8 = row},
                    .basis = &e.draft_table_basis_},
                   e.DraftTable(session),
                   base.mixed + std::size_t{slot[i]} * full_head.cols,
                   logits_of(i) + prefix, 1, error))
        return false;
      MaskDraftLogits(logits_of(i) + prefix, session.mtp_.draft_ids,
                      kMtpDraftExtraRows, e.stream_);
    }
    return true;
  }
  bool full() {
    if (!active)
      return true;
    if (e.model_->has_full_draft_copy())
      return e.ProjectDraftCopy(base.mixed, e.batch_logits_, error, n);
    return e.DenseBatch(full_head, base.mixed, e.batch_logits_, n, error,
                        head_input);
  }
  bool terms() {
    if (!active)
      return true;
    for (std::uint32_t i = 0; i < n; ++i) {
      const Session& session = *items[i].session;
      const float* x =
          base.mixed + std::size_t{slot[i]} * e.config().hidden_size;
      if (!(slot[i] < subset_rows
                ? e.DraftHeadLora(session, x, logits_of(i), error)
                : e.HeadLora(session, x, logits_of(i), 1, error)))
        return false;
    }
    return true;
  }
  bool sample() {
    if (!active)
      return true;
    const auto stride = mixed || !subset_rows ? vocab : kSmall;
    for (std::uint32_t i = 0; i < n;) {
      if (!items[i].session->CheckCancellation(nullptr)) {
        ++i;
        continue;
      }
      // Reduce consecutive slots with the same vocabulary and result
      // layout together. Each request keeps its own draft ID mapping.
      const auto rows = rows_of(i);
      const bool top = items[i].output.candidates != nullptr;
      auto end = i + 1;
      while (end < n && (items[end].output.candidates != nullptr) == top &&
             rows_of(end) == rows && slot[end] == slot[end - 1] + 1 &&
             items[end].session->CheckCancellation(nullptr))
        ++end;
      // Item i's greedy token stays at base.mtp_token[i] for a following
      // body on the device (MtpGreedyChain).
      if (top)
        MtpTopCandidates(logits_of(i), s_.mtp_ids, s_.mtp_scratch_ids, rows,
                         e.stream_, end - i, stride);
      else
        Argmax(logits_of(i), s_.mtp_argmax, base.mtp_token + i, end - i, rows,
               e.stream_, stride);
      auto* ids = top ? s_.mtp_ids
                      : reinterpret_cast<std::uint32_t*>(base.mtp_token + i);
      const auto pitch = top ? kMtpCandidateStride : 1;
      const auto count = top ? std::min<std::size_t>(rows, kMtpCandidates) : 1;
      for (auto j = i; j < end; ++j)
        if (slot[j] < subset_rows)
          RemapDraftIds(
              ids + (j - i) * pitch, count, static_cast<std::uint32_t>(prefix),
              items[j].session->mtp_.draft_ids, kMtpDraftExtraRows, e.stream_);
      void* host = top ? static_cast<void*>(e.batch_candidates_host_ + i)
                       : static_cast<void*>(token_host + i);
      if (!Check(hipMemcpyAsync(host, ids, (end - i) * pitch * sizeof(*ids),
                                hipMemcpyDeviceToHost, e.stream_),
                 error))
        return false;
      i = end;
    }
    return true;
  }
};
void Executor::BindMtpBatchPlans() {
  using namespace core::plan;
  auto build = [&](auto program) {
    LaunchList list{{{"inputs"}}, {}, {}};
    KernelTable kernels;
    program([&](std::string_view n, Kernel k, std::initializer_list<Buffer> r,
                std::initializer_list<Buffer> w) {
      kernels.emplace(n, k);
      list.launches.push_back({n, Shape::PassRows(), r, w});
    });
    list.outputs = list.launches.back().writes;
    return BuildPlan(std::move(list), kernels);
  };
  using B = MtpBatchPass;
  for (unsigned cache = 0; cache < mtp_batch_plans_.size(); ++cache)
    mtp_batch_plans_[cache] = build([&](auto add) {
      add("embedding", FamilyKernel<&B::embedding>, {{"inputs"}}, {{"emb"}});
      add("hidden", FamilyKernel<&B::hidden>, {{"inputs"}}, {{"hidden"}});
      add("project", FamilyKernel<&B::project>, {{"emb"}, {"hidden"}},
          {{"res"}});
      add("mix", FamilyKernel<&B::mix>, {{"res"}}, {{"mixed"}, {"qkv"}});
      if (cache) {
        add("cache", FamilyKernel<&B::cache>, {{"qkv"}}, {{"kv"}});
      } else {
        add("attention", FamilyKernel<&B::attention>, {{"qkv"}}, {{"ctx"}});
        add("tail", FamilyKernel<&B::prepare_tail>, {{"ctx"}, {"res"}},
            {{"tail"}});
        add("ffn_mix", FamilyKernel<&B::ffn_mix>, {{"tail"}}, {{"ffn"}});
        add("experts", FamilyKernel<&B::experts>, {{"ffn"}}, {{"res"}});
        add("carry", FamilyKernel<&B::carry>, {{"res"}}, {{"hidden"}});
      }
    });
  using H = MtpHeadPass;
  for (unsigned key = 0; key < mtp_head_plans_.size(); ++key)
    mtp_head_plans_[key] = build([&](auto add) {
      add("norm", FamilyKernel<&H::norm>, {{"inputs"}}, {{"xn"}});
      add("mix", FamilyKernel<&H::mix>, {{"xn"}}, {{"x"}});
      if (key == 0)
        add("full", FamilyKernel<&H::full>, {{"x"}}, {{"logits"}});
      if (key == 1)
        add("mixed_head", FamilyKernel<&H::mixed_head>, {{"x"}}, {{"logits"}});
      const bool trellis_subset = key == 2 && model_->output().has_descriptor();
      if (key == 2) {
        if (trellis_subset)
          add("subset_exl3", FamilyKernel<&H::subset_exl3>, {{"x"}},
              {{"logits"}});
        else
          add("subset", FamilyKernel<&H::subset>, {{"x"}}, {{"logits"}});
      }
      if (!trellis_subset)
        add("terms", FamilyKernel<&H::terms>, {{"x"}, {"logits"}},
            {{"logits"}});
      add("sample", FamilyKernel<&H::sample>, {{"logits"}}, {{"candidates"}});
    });
}

bool Executor::CheckMtpBodies(std::span<const MtpBatchItem> items,
                              std::string* error) {
  const Config& c = config();
  if (!has_mtp() || items.empty() || items.size() > kBatchSessions) {
    return Fail(error, "invalid MTP body batch");
  }
  const auto packed = core::BatchRows::PackTokens(items, scratch_rows_, {});
  using Error = core::BatchRows::Error;
  if (packed.error == Error::Duplicate)
    return Fail(error, "MTP body requests must be independent");
  if (packed.error == Error::Capacity)
    return Fail(error, "MTP body batch exceeds executor capacity");
  if (packed.error != Error::None)
    return Fail(error, "invalid MTP body request");
  for (const auto& item : items) {
    const auto n = item.tokens.size();
    if (item.session->owner_ != this || !item.session->mtp_enabled_ ||
        n > kDecodeRows ||
        (item.hidden_row < 0 &&
         (n != 1 || !item.session->mtp_.residual_valid || item.kv_only)) ||
        (item.hidden_row >= 0 &&
         static_cast<std::uint32_t>(item.hidden_row) + n >
             options_.max_speculative) ||
        item.session->mtp_.position + n > item.session->max_context_) {
      return Fail(error, "invalid MTP body request");
    }
    for (const auto token : item.tokens) {
      if (token < 0 || static_cast<std::uint32_t>(token) >= c.vocab_size)
        return Fail(error, "MTP token out of range");
    }
  }
  return true;
}

bool Executor::SubmitMtpBatch(std::span<const MtpBatchItem> items,
                              std::string* error) {
  const auto stage = [&](auto cohort) {
    return diagnostics_active_ &&
                   std::ranges::all_of(
                       cohort,
                       [](const auto& item) { return item.hidden_row >= 0; })
               ? DiagnosticStage::kCatchUp
               : DiagnosticStage::kDraft;
  };
  DiagnosticPhase diagnostic(*this, stage(items));
  if (!CheckMtpBodies(items, error))
    return false;
  std::array<MtpBatchItem, kBatchSessions> split{};
  return core::BatchRows::ForCohorts(
      items, std::span<MtpBatchItem>(split),
      [](const auto& item) { return item.session->HasBodyTerms(); },
      [](const auto& item) { return item.kv_only; }, MtpCacheSupported(),
      [&](std::size_t count, std::size_t total) {
        if (count >= 2 && count != total)
          mixed_kv_only_cohorts_.fetch_add(1, std::memory_order_relaxed);
      },
      [&](auto cohort, bool cache_only) {
        DiagnosticPhase packed(*this, stage(cohort));
        return RunMtpCohort(cohort, cache_only, error);
      });
}

bool Executor::RunMtpCohort(std::span<const MtpBatchItem> items,
                            bool cache_only, std::string* error) {
  if (!AnyActive(items))
    return true;
  if (items.size() == 1) {
    const auto& item = items.front();
    return MtpForward(*item.session, item.tokens, item.hidden_row,
                      {.kv_only = item.kv_only}, error);
  }
  MtpCohort cohort{.items = items};
  // batch_controls_ is allocated on the first packed pass; read it after.
  if (!AllocateBatch(error) ||
      !BeginMtpCohort(cohort, batch_controls_, true, error))
    return false;
  const Scratch base = s_;
  CountSync();
  if (!runtime_.RunPacked(
          s_, base,
          [&] {
            return QueueMtpCohort(cohort, base, cache_only, nullptr,
                                  batch_controls_, error);
          },
          [&](hipError_t status) { return Check(status, error); }))
    return false;
  return FinishMtpCohort(cohort, error);
}

bool Executor::BeginMtpCohort(MtpCohort& cohort, Session::Control* controls,
                              bool stage_tokens, std::string* error) {
  const auto items = cohort.items;
  cohort.rows = 0;
  for (std::size_t i = 0; i < items.size(); ++i) {
    cohort.offsets[i] = cohort.rows;
    cohort.rows += items[i].tokens.size();
    cohort.final_rows[i] = cohort.rows - 1;
  }
  for (const auto& item : items) {
    auto& session = *item.session;
    if (!session.Cancelled())
      session.BeforeAppend(true,
                           static_cast<std::uint32_t>(item.tokens.size()));
  }
  for (const auto& item : items)
    if (!item.session->Cancelled())
      item.session->PreserveSnapshots(item.session->position_,
                                      item.session->mtp_.position);
  for (std::size_t i = 0; i < items.size(); ++i) {
    const auto& item = items[i];
    auto& session = *item.session;
    cohort.writes[i].Bind(session.mtp_.position, session.mutation_epoch_,
                          static_cast<std::uint32_t>(item.tokens.size()));
    session.StageInput(
        stage_tokens ? item.tokens : std::span<const std::int32_t>{},
        tokens_host_ + cohort.offsets[i], controls[i], item.hidden_row);
  }
  return true;
}

bool Executor::QueueMtpCohort(MtpCohort& cohort, const Scratch& base,
                              bool cache_only,
                              const std::int32_t* device_tokens,
                              const Session::Control* controls,
                              std::string* error) {
  const auto items = cohort.items;
  if (!AnyActive(items))
    return true;
  // Each session's LoRA hooks over its rows of the MTP block.
  std::array<LoraPassSpan, kBatchSessions> lora_spans{};
  for (std::size_t i = 0; i < items.size(); ++i)
    lora_spans[i] = {
        cohort.offsets[i] + static_cast<std::uint32_t>(items[i].tokens.size()),
        items[i].session->lora_words_.get()};
  const LoraPassScope lora_scope(*this,
                                 std::span(lora_spans.data(), items.size()),
                                 BatchHasBodyTerms(items));
  MtpBatchPass pass{
      *this,      items,         cohort.offsets, cohort.final_rows,
      lora_spans, cohort.writes, base,           cohort.rows,
      cache_only, error,         device_tokens,  controls};
  return core::plan::ExecutePlan(mtp_batch_plans_[cache_only], &pass);
}

bool Executor::FinishMtpCohort(MtpCohort& cohort, std::string* error) {
  const auto items = cohort.items;
  for (std::size_t i = 0; i < items.size(); ++i) {
    const auto& item = items[i];
    auto& session = *item.session;
    if (session.Cancelled())
      continue;
    if (!cohort.writes[i].Resolve(item.tokens.size(), [&](std::uint32_t end) {
          session.mtp_.blocks =
              PooledBlocksAt(config(), end, session.mtp_.blocks).after;
          session.mtp_.residual_valid = !item.kv_only;
          return true;
        }))
      return Fail(error, "stale draft publication");
    if (diagnostics_active_ && item.hidden_row >= 0)
      cycle_diagnostics_.catch_up_rows += item.tokens.size();
  }
  return true;
}

bool Executor::CheckMtpHeads(std::span<const MtpHeadItem> items,
                             std::string* error) {
  if (wide_lease_.owner && items.size() > 1)
    return Fail(error, "wide verification still owns the packed output");
  if (!has_mtp() || items.empty() || items.size() > kBatchSessions ||
      items.size() > scratch_rows_) {
    return Fail(error, "invalid MTP head batch");
  }
  for (std::size_t i = 0; i < items.size(); ++i) {
    const auto& item = items[i];
    if (item.session == nullptr || item.session->owner_ != this ||
        !item.session->mtp_enabled_ || item.session->mtp_.position == 0 ||
        !item.session->mtp_.residual_valid || item.output.kv_only ||
        item.output.trace != nullptr ||
        (item.output.token == nullptr && item.output.candidates == nullptr)) {
      return Fail(error, "invalid MTP head request");
    }
    for (std::size_t j = 0; j < i; ++j) {
      if (items[j].session == item.session) {
        return Fail(error, "MTP head requests must be independent");
      }
    }
  }
  return true;
}

Executor::MtpHeadLayout Executor::LayOutMtpHeads(
    std::span<const MtpHeadItem> items) {
  const auto n = static_cast<std::uint32_t>(items.size());
  // Each request keeps the head it chose. A small-head row's logits are the
  // prefix rows then the table rows, kSmall wide. When every row reads the
  // small head they go through one projection over the shared prefix, then
  // one over each request's own table. A mixed batch reads the full head
  // anyway, so all rows go through it once (main's cost) and each small-head
  // row gathers its table rows from its own full logits.
  const auto& prefix_head = model_->draft_output();
  const auto& full_head = model_->output();
  const std::size_t vocab = full_head.rows;
  const std::size_t prefix = prefix_head.rows;
  const std::size_t kSmall = prefix + kMtpDraftExtraRows;
  MtpHeadLayout layout;
  for (std::uint32_t i = 0; i < n; ++i)
    layout.subset_rows +=
        UseDraftSubset(*items[i].session, items[i].output.draft_subset);
  // The prefix projection lands in the buffer's tail, then moves to its rows.
  if (layout.subset_rows != 0 && layout.subset_rows * (kSmall + prefix) +
                                         (n - layout.subset_rows) * vocab >
                                     kBatchSessions * vocab)
    layout.subset_rows = 0;
  layout.mixed = layout.subset_rows != 0 && layout.subset_rows != n;
  for (std::uint32_t i = 0, a = 0, b = layout.subset_rows; i < n; ++i)
    layout.slot[i] =
        layout.subset_rows != 0 &&
                UseDraftSubset(*items[i].session, items[i].output.draft_subset)
            ? a++
            : b++;
  if (diagnostics_active_ && model_->output().has_descriptor() &&
      !model_->has_full_draft_copy() &&
      (layout.mixed || layout.subset_rows == 0))
    cycle_diagnostics_.head_segments += (vocab + 127) / 128;
  return layout;
}

bool Executor::QueueMtpHeads(std::span<const MtpHeadItem> items,
                             const MtpHeadLayout& layout, const Scratch& base,
                             std::int32_t* token_host, std::string* error) {
  if (!AnyActive(items))
    return true;
  MtpHeadPass pass{*this, items,     base, layout.slot, layout.subset_rows,
                   error, token_host};
  const unsigned key = layout.mixed ? 1 : layout.subset_rows ? 2 : 0;
  return core::plan::ExecutePlan(mtp_head_plans_[key], &pass);
}

bool Executor::MtpHeads(std::span<const MtpHeadItem> items,
                        std::string* error) {
  if (wide_lease_.owner && items.size() > 1)
    return Fail(error, "wide verification still owns the packed output");
  DiagnosticPhase diagnostic(*this, DiagnosticStage::kHead);
  selected_logits_ = nullptr;
  if (!CheckMtpHeads(items, error))
    return false;
  const auto& head = model_->mtp().nextn_head;
  if (!AnyActive(items))
    return true;
  if (items.size() == 1) {
    for (const auto& item : items) {
      if (!item.session->CheckCancellation(nullptr))
        continue;
      if (!MtpHead(*item.session, head, item.session->mtp_.h,
                   item.output.token != nullptr,
                   item.output.candidates != nullptr,
                   UseDraftSubset(*item.session, item.output.draft_subset)
                       ? item.session
                       : nullptr,
                   error))
        return false;
      CountSync();
      if (!Check(hipStreamSynchronize(stream_), error))
        return false;
      if (item.output.token != nullptr)
        *item.output.token = *mtp_token_host_;
      if (item.output.candidates != nullptr)
        *item.output.candidates = *mtp_candidates_host_;
    }
    return true;
  }
  if (!AllocateBatch(error)) {
    return false;
  }
  const auto layout = LayOutMtpHeads(items);
  const std::size_t prefix = model_->draft_output().rows;
  const std::size_t kSmall = prefix + kMtpDraftExtraRows;
  const Scratch base = s_;
  CountSync();
  if (!runtime_.RunPacked(
          s_, base,
          [&] {
            return QueueMtpHeads(items, layout, base, mtp_token_host_, error);
          },
          [&](hipError_t status) { return Check(status, error); }))
    return false;
  for (std::size_t i = 0; i < items.size(); ++i) {
    if (items[i].session->Cancelled())
      continue;
    if (items[i].output.token != nullptr)
      *items[i].output.token =
          items[i].output.candidates
              ? static_cast<std::int32_t>(batch_candidates_host_[i].ids[0])
              : mtp_token_host_[i];
    if (items[i].output.candidates != nullptr) {
      const auto& selected = batch_candidates_host_[i];
      auto& result = *items[i].output.candidates;
      result.size = std::min<std::size_t>(kMtpCandidates,
                                          layout.slot[i] < layout.subset_rows
                                              ? kSmall
                                              : config().GenerationVocabSize());
      std::copy_n(selected.ids.begin(), result.size, result.ids.begin());
      std::copy_n(selected.logits.begin(), result.size, result.logits.begin());
    }
  }
  return true;
}

bool Executor::MtpGreedyChain(std::span<const MtpHeadItem> heads,
                              std::span<const MtpBatchItem> catch_up,
                              std::uint32_t depth,
                              std::span<std::int32_t> tokens,
                              std::string* error) {
  const auto n = static_cast<std::uint32_t>(heads.size());
  if (n < 2 || depth == 0 || depth > options_.max_speculative ||
      tokens.size() != std::size_t{depth} * n ||
      std::ranges::any_of(heads, [](const auto& item) {
        return item.output.token == nullptr ||
               item.output.candidates != nullptr;
      }))
    return Fail(error, "invalid MTP draft chain");
  // The catch-up is one packed proposing cohort (as SubmitMtpBatch would
  // run it), with the heads' body terms, so no cohort split is skipped.
  const bool terms = heads.front().session->HasBodyTerms();
  if (!catch_up.empty() &&
      (catch_up.size() < 2 || !CheckMtpBodies(catch_up, error) ||
       std::ranges::any_of(catch_up, [&](const auto& item) {
         return item.kv_only || item.hidden_row < 0 ||
                item.session->HasBodyTerms() != terms;
       })))
    return Fail(error, "invalid MTP draft chain catch-up");
  if (std::ranges::any_of(heads, [&](const auto& item) {
        return item.session->HasBodyTerms() != terms;
      }))
    return Fail(error, "MTP draft chain sessions need one body cohort");
  DiagnosticPhase diagnostic(*this, DiagnosticStage::kDraft);
  selected_logits_ = nullptr;
  if (!AllocateBatch(error))
    return false;
  // Every body reads its token from the device (QueueMtpCohort) and its
  // control from its depth's slot, and every head downloads its tokens to
  // its depth's row: no host buffer a queued copy still reads is written
  // again before the single drain below. The catch-up alone uses
  // tokens_host_ and batch_controls_.
  std::array<std::int32_t, kBatchSessions> unused{};
  std::array<MtpBatchItem, kBatchSessions> bodies{};
  for (std::uint32_t i = 0; i < n; ++i)
    bodies[i] = {heads[i].session, std::span<const std::int32_t>(&unused[i], 1),
                 -1, false};
  MtpCohort first{.items = catch_up};
  MtpCohort body{.items = std::span<const MtpBatchItem>(bodies.data(), n)};
  const Scratch base = s_;
  const auto queue = [&] {
    if (!catch_up.empty()) {
      if (!BeginMtpCohort(first, batch_controls_, true, error) ||
          !QueueMtpCohort(first, base, false, nullptr, batch_controls_, error))
        return false;
      s_ = base;
      if (!FinishMtpCohort(first, error))
        return false;
    }
    // A head skipped for cancellation leaves its slot; a valid token keeps
    // its body's embedding in range.
    if (!Check(hipMemsetAsync(base.mtp_token, 0, n * sizeof(std::int32_t),
                              stream_),
               error))
      return false;
    for (std::uint32_t d = 0; d < depth; ++d) {
      if (!CheckMtpHeads(heads, error))
        return false;
      const auto layout = LayOutMtpHeads(heads);
      if (!QueueMtpHeads(heads, layout, base, chain_tokens_host_ + d * n,
                         error))
        return false;
      s_ = base;
      if (d + 1 == depth)
        break;
      if (!CheckMtpBodies(body.items, error))
        return false;
      auto* controls = chain_controls_ + d * n;
      // The host advances each session's draft position now, before the
      // drain. Every queued write began with AppendReceipt::BeginWrite,
      // which moved that session's mutation epoch, so on any later failure
      // (a pass, the drain, a token check) RunIsolatedBatch fails and
      // invalidates exactly those sessions; a session none of whose writes
      // began keeps its epoch and is retried alone.
      if (!BeginMtpCohort(body, controls, false, error) ||
          !QueueMtpCohort(body, base, false, base.mtp_token, controls, error))
        return false;
      s_ = base;
      if (!FinishMtpCohort(body, error))
        return false;
    }
    return true;
  };
  CountSync();
  if (!runtime_.RunPacked(s_, base, queue, [&](hipError_t status) {
        return Check(status, error);
      }))
    return false;
  const auto vocab = config().GenerationVocabSize();
  for (std::size_t j = 0; j < tokens.size(); ++j) {
    const auto token = chain_tokens_host_[j];
    if (heads[j % n].session->Cancelled())
      continue;
    if (token < 0 || static_cast<std::uint32_t>(token) >= vocab)
      return Fail(error, "MTP token out of range");
    tokens[j] = token;
  }
  return true;
}

bool Executor::QuantizeBatch(const float* x, std::uint32_t rows,
                             std::uint32_t cols, std::string* error) {
  // Quantize once for all independent rows. The prefill staging allocation
  // is idle during batch decoding; borrow it without adding another buffer.
  const auto padded = (rows + kDecodeRows - 1) / kDecodeRows * kDecodeRows;
  const auto bytes = ::gufo::hip::ggml::PackedRowsBytes(padded, cols);
  if (bytes > Q8TiledBytes(scratch_rows_, model_->max_q8_cols()))
    return Fail(error, "batched projection exceeds activation scratch");
  void* quantized = s_.x_q8t;
  // No padding rows are cleared: every consumer reads only its `count`
  // rows (upstream #1321 dropped that memset).
  if (::gufo::hip::ggml::PackRows(x, quantized, rows, cols, stream_) != 0)
    return Fail(error, "batched activation quantization failed");
  return true;
}

bool Executor::DenseBatch(const DeviceTensor& w, const float* x, float* out,
                          std::uint32_t rows, std::string* error,
                          ConvertedRows input) {
  return DenseBatchImpl(w, x, out, rows, error, input, true);
}

bool Executor::DenseBatchImpl(const DeviceTensor& w, const float* x, float* out,
                              std::uint32_t rows, std::string* error,
                              ConvertedRows input, bool terms) {
  // Short prefill slabs retain the matrix arithmetic of the scalar executor.
  if (rows <= kDecodeRows && prefill_phase)
    input.q8 = nullptr;
  return RunDense({stream_, exl3_, nullptr, input}, w,
                  {x, input.q8, rows, w.cols}, out, error, true, terms);
}

bool Executor::ProjectBatchInputs(const DeviceLayer& l, std::uint32_t rows,
                                  std::string* error, bool cache_only,
                                  ConvertedRows mixed) {
  if (cache_only)
    return MtpKvProjection(l, rows, true, error, mixed);
  const auto& plans = lora_pass_.plans->batch->layers[LayerIndex(l)];
  BatchCall call{*this, l, rows, error};
  call.mixed = mixed;
  return RunLayerPlan(plans.inputs, &call, error);
}

bool Executor::MoeBatch(const DeviceLayer& l, const float* x, float* out,
                        unsigned rows, std::string* error, ConvertedRows mixed,
                        std::span<const MoeSumRun> sum_runs) {
  const auto& plan = lora_pass_.plans->batch->layers[LayerIndex(l)];
  const unsigned key =
      unsigned(rows > kDecodeRows) | unsigned(mixed.q8 != nullptr) * 2;
  BatchCall call{*this, l, rows, error};
  call.x = x;
  call.out = out;
  call.mixed = mixed;
  call.shared_fused = plan.shared_gate;
  call.shared_projection = plan.shared_projection;
  call.sum_runs = sum_runs;
  return RunLayerPlan(plan.moe[key], &call, error);
}

std::array<bool, kBatchSessions> Executor::BatchRowTerms(
    std::span<const LaneRequest> items, std::span<const unsigned> offsets,
    float* output, unsigned layer, adapt::AbliterationPoint point,
    unsigned rows) const {
  static_assert(kMaxAdditiveProfiles <= kMaxAdditiveBlocks);
  using P = adapt::AbliterationPoint;
  const bool residual = point == P::kResidual;
  const unsigned site = (residual           ? 2U
                         : point == P::kMlp ? 1U
                                            : 0U) *
                            config().num_layers +
                        layer;
  std::array<AbliterationSpan, kBatchSessions> remove{};
  std::array<AbliterationAddSpan, kBatchSessions> add{};
  std::array<bool, kBatchSessions> changed{};
  for (std::size_t i = 0; i < items.size(); ++i) {
    const auto& session = *items[i].session;
    const auto end = offsets[i] + static_cast<unsigned>(items[i].tokens.size());
    const auto [settings, mask] = SiteAdds(session, site);
    remove[i] = {end, residual ? ResidualAbliterationAt(session, layer)
                               : SiteAbliteration(session, site)};
    add[i] = {end, settings, mask};
    changed[i] = remove[i].settings || mask;
  }
  ApplyRowTerms(output, layer, point, rows,
                std::span(remove).first(items.size()),
                std::span(add).first(items.size()));
  return changed;
}

bool Executor::ForwardBatch(std::span<const LaneRequest> items,
                            std::string* error) {
  return SubmitPackedTarget(items, nullptr, error);
}

bool Executor::ForwardWide(Session& session,
                           std::span<const std::int32_t> tokens,
                           std::string* error) {
  const LaneRequest item{.session = &session,
                         .tokens = tokens,
                         .targets = {},
                         .selected = tokens.size(),
                         .provisional = true};
  session.wide_pass_undone_ = false;
  if (wide_lease_.owner && wide_lease_.owner != &session)
    return Fail(error, "wide verification already owns the segment records");
  const NgramHistory ngram = session.ngram_;
  WideSlotFrame slots{*this, session, ngram, {}, error};
  bool ok;
  try {
    ok = SubmitPackedTarget(std::span(&item, 1), &slots, error);
  } catch (...) {
    slots.error = nullptr;
    session.wide_pass_undone_ = slots.Recover();
    throw;
  }
  if (ok && !session.Cancelled())
    return true;
  std::string undo_error;
  slots.error = &undo_error;
  session.wide_pass_undone_ = slots.Recover();
  if (ok)  // cancelled: the pass skipped its remaining layers
    (void)session.CheckCancellation(error);
  else if (!session.wide_pass_undone_ && !undo_error.empty() &&
           error != nullptr)
    *error += "; " + undo_error;
  return false;
}

void Executor::AbandonWide(Session& session) {
  if (wide_lease_.owner != &session)
    return;
  wide_lease_ = {};
  const std::lock_guard lock(session.chain_.mutex);
  session.chain_.broken = true;
}

bool Executor::SubmitPackedTarget(std::span<const LaneRequest> items,
                                  WideSlotFrame* wide, std::string* error) {
  static_assert(kWideSegmentRows == kDecodeRows);
  if (wide_lease_.owner &&
      (items.size() != 1 || items.front().session != wide_lease_.owner))
    return Fail(error, "wide verification still owns the packed output");
  DiagnosticPhase diagnostic(*this, DiagnosticStage::kTarget);
  selected_logits_ = nullptr;
  wide_rows_ = 0;
  dflash_tap_rows_ = 0;
  const Config& c = config();
  if (items.empty() || items.size() > kBatchSessions ||
      (wide && items.size() != 1)) {
    return Fail(error, "decode batch must contain 1..8 sessions");
  }
  std::array<core::plan::LaneRows, kBatchSessions> geometry;
  core::plan::PassFrame frame{std::span(geometry).first(items.size())};
  if (!frame.Admit(items, {.rows = scratch_rows_, .reject_cancelled = false},
                   this, c.vocab_size, error))
    return false;
  std::array<std::uint32_t, kBatchSessions> offsets{};
  std::array<core::plan::AppendReceipt, kBatchSessions> writes;
  const auto rows = frame.rows;
  std::uint32_t max_tokens = 0;
  for (std::size_t i = 0; i < items.size(); ++i) {
    const auto& item = items[i];
    const auto& lane = geometry[i];
    if (lane.selected != lane.count || !item.targets.empty())
      return Fail(error, "packed decode requires logits for every row");
    if (wide ? lane.count > max_copy_rows() || lane.count <= kDecodeRows ||
                   !item.provisional || !item.session->mtp_enabled_
             : lane.count > kDecodeRows ||
                   lane.count > options_.max_logit_rows ||
                   (item.provisional && lane.count > options_.max_speculative))
      return Fail(error, "invalid session or chain in decode batch");
    offsets[i] = lane.first;
    max_tokens = std::max(max_tokens, lane.count);
    writes[i].Bind(lane.state->position_, lane.state->mutation_epoch_,
                   lane.count);
  }
  if (!AnyActive(items))
    return true;
  // Each session's LoRA hooks over its rows of the batch.
  std::array<LoraPassSpan, kBatchSessions> lora_spans{};
  for (std::size_t i = 0; i < items.size(); ++i)
    lora_spans[i] = {
        offsets[i] + static_cast<std::uint32_t>(items[i].tokens.size()),
        items[i].session->lora_words_.get()};
  const LoraPassScope lora_scope(*this,
                                 std::span(lora_spans.data(), items.size()),
                                 BatchHasBodyTerms(items));
  for (const auto& item : items) {
    auto& session = *item.session;
    if (!session.Cancelled())
      session.BeforeAppend(false,
                           static_cast<std::uint32_t>(item.tokens.size()));
  }
  // A chain stored below on the stream must be complete
  // before anything returns: a later reader of an emptied chain copies the
  // states on other streams.
  TargetWorkspace work{.e = *this,
                       .drain_status = wide ? &wide->drain_status : nullptr};
  for (const auto& item : items)
    if (!item.session->Cancelled())
      item.session->PreserveSnapshots(item.session->position_,
                                      item.session->mtp_.position);
  if (!frame.ResolvePending(items, runtime_.programs().sequence,
                            PrefixCommit::Pending{*this, error}))
    return false;
  for (const auto& item : items) {
    auto& session = *item.session;
    const auto n = static_cast<std::uint32_t>(item.tokens.size());
    if (!session.chain_.BeginWrite(session, n, nullptr, error) ||
        (item.provisional &&
         !session.rollback_.BeginWrite(session, n, kDecodeRows, error)))
      return false;
    if (session.kvarn_ && !session.Cancelled() &&
        !session.kvarn_state_.BeginWrite(
            session, static_cast<std::uint32_t>(item.tokens.size()), false,
            error))
      return false;
  }
  const core::plan::SegmentRows wide_rows{0, rows, kDecodeRows};
  if (wide && !EnsureWideSegments(wide_rows.segments() - 1, error))
    return false;
  // Segments of one item: rows [offset, offset + count) start at position
  // `start` with `blocks` pooled indexer blocks, exactly as consecutive
  // verification passes of at most kDecodeRows would.
  struct Segment {
    std::uint32_t offset, count, start, blocks;
    PooledBlocks pooled;
    const Session::Control* control;
  };
  std::array<Segment,
             std::max<std::size_t>(kBatchSessions, kWideRows / kDecodeRows)>
      segments;
  const auto segments_of = [&](std::size_t i) {
    return wide ? std::span(segments).first(wide_rows.segments())
                : std::span(segments).subspan(i, 1);
  };
  for (std::size_t i = 0; i < items.size(); ++i) {
    auto& session = *items[i].session;
    auto start = session.position_;
    auto blocks = session.blocks_;
    const auto lane_segments = segments_of(i);
    for (std::size_t j = 0; j < lane_segments.size(); ++j) {
      const auto n = wide ? wide_rows.rows(j)
                          : static_cast<std::uint32_t>(items[i].tokens.size());
      const auto pooled = PooledBlocksAt(c, start + n, blocks);
      lane_segments[j] = {wide ? wide_rows.offset(j) : offsets[i],
                          n,
                          start,
                          blocks,
                          pooled,
                          j == 0 ? session.control_ : wide_controls_ + j};
      start += n;
      blocks = pooled.after;
    }
  }
  if (!AllocateBatch(error)) {
    return false;
  }
  const bool batch_gdn =
      items.size() > 1 && lora_pass_.plans->batch->gdn_supported;
  if (ple_pending_ && !WaitPle(error)) {
    return false;
  }
  FinishPrefetch();
  batch_rows_ = 0;
  for (std::size_t i = 0; i < items.size(); ++i) {
    const auto& item = items[i];
    auto& session = *item.session;
    if (!writes[i].BeginWrite())
      return Fail(error, "stale packed target write");
    session.SetTargetWindow(
        item.provisional ? static_cast<std::uint32_t>(item.tokens.size()) : 0,
        wide != nullptr);
    if (wide) {
      wide->journal.armed = true;
      wide_lease_ = {&session, session.mutation_epoch_, wide_rows};
    }
    session.StageInput(item.tokens, tokens_host_ + offsets[i],
                       batch_controls_[i]);
  }
  std::array<NgramHistory, kBatchSessions> next_ngram;
  PleInput ple{*this, next_ngram};
  if (!ple.Prepare(items, frame, error))
    return false;

  const Scratch base = s_;
  // Detectors score every row of the batch when any session detects; each
  // detecting session keeps its own rows (as a single-session pass would).
  const bool detect = std::ranges::any_of(
      items, [&](const LaneRequest& item) { return Detects(*item.session); });
  // Every exit restores the ordinary single-session scratch view. Enqueued
  // work is drained before a caller can reuse its pinned staging buffers.
  const auto body = [&]() -> bool {
    if (!AnyActive(items))
      return true;
    for (std::size_t i = 0; i < items.size(); ++i) {
      if (!Check(hipMemcpyAsync(items[i].session->control_, batch_controls_ + i,
                                sizeof(Session::Control), hipMemcpyHostToDevice,
                                stream_),
                 error)) {
        return false;
      }
    }
    if (wide) {
      if (!runtime_.programs().sequence.state_plan().Prepare(wide))
        return false;
      wide->journal.base = true;
      // Later segments read their own positions; their controls stage in
      // the batch slots a single-session pass leaves unused.
      const auto segs = segments_of(0);
      for (std::size_t s = 1; s < segs.size(); ++s) {
        batch_controls_[s] = batch_controls_[0];
        batch_controls_[s].position = segs[s].start;
        batch_controls_[s].blocks = segs[s].blocks;
        if (!Check(hipMemcpyAsync(wide_controls_ + s, batch_controls_ + s,
                                  sizeof(Session::Control),
                                  hipMemcpyHostToDevice, stream_),
                   error))
          return false;
      }
    }
    if (wide)
      wide->journal.written = true;
    if (!Check(hipMemcpyAsync(base.tokens, tokens_host_,
                              rows * sizeof(std::int32_t),
                              hipMemcpyHostToDevice, stream_),
               error)) {
      return false;
    }
    embed_tokens_(model_->token_embd().data, base.tokens, base.res, rows,
                  c.hidden_size, c.hc_count, stream_);
    for (std::size_t i = 0; i < items.size(); ++i) {
      items[i].session->vision_input_.Inject(
          base.res + std::size_t{offsets[i]} * c.HcDim(),
          items[i].session->position_, items[i].tokens.size(), c.hidden_size,
          c.hc_count, stream_);
    }
    const auto& layers = model_->layers();
    bool normed = false;
    // Every row of a batch (at most kBatchSessions * kDecodeRows) fits the
    // tap buffer; sessions find theirs at their batch offset.
    const bool taps =
        dflash_taps_ != nullptr && rows <= options_.dflash_rows &&
        std::any_of(items.begin(), items.end(), [](const auto& item) {
          return item.session->dflash_taps_;
        });
    ConvertedRows xn_input;
    HcMixed mixed;
    bool cancelled = false;
    const auto mix = [&](unsigned il, families::decoder::Mixer mixer) {
      if (!AnyActive(items)) {
        cancelled = true;
        return false;
      }
      const auto& l = layers[il];
      if (c.IsPleLayer(il) && !WaitPle(error))
        return false;
      // The PLE projections of runs of consecutive segment rows, one read of
      // the weights per run. A run grows while it stays a vector batch and
      // both weights' vector routes are row-independent (DenseVectorRows), so
      // every row keeps its solo arithmetic; otherwise (and in a prompt-phase
      // pass) each segment projects alone.
      if (c.IsPleLayer(il)) {
        const bool merge =
            DenseVectorRows(l.ple_key) && DenseVectorRows(l.ple_value);
        std::uint32_t first = 0, count = 0;
        const auto project = [&] {
          if (!count)
            return true;
          s_ = RowScratch(base, first);
          const LoraRowScope scope(*this, first);
          return PleProject(l, count, error);
        };
        for (std::size_t i = 0; i < items.size(); ++i)
          for (const auto& seg : segments_of(i)) {
            if (count && (!merge || seg.offset != first + count ||
                          MatrixRows(count + seg.count))) {
              if (!project())
                return false;
              count = 0;
            }
            if (!count)
              first = seg.offset;
            count += seg.count;
          }
        if (!project())
          return false;
      }
      for (std::size_t i = 0; i < items.size(); ++i) {
        const auto& item = items[i];
        if (item.session->Cancelled() || !c.IsPleLayer(il))
          continue;
        auto& session = *item.session;
        const auto segs = segments_of(i);
        for (std::size_t s = 0; s < segs.size(); ++s) {
          s_ = RowScratch(base, segs[s].offset);
          auto records =
              item.provisional ? session.ple_snapshots_ : RollbackRows{};
          if (s != 0) {
            const auto& seg = wide_segments_[s - 1];
            if (!Check(hipMemcpyAsync(seg.ple_start, session.ple_history_,
                                      c.PleHistoryElements() * sizeof(float),
                                      hipMemcpyDeviceToDevice, stream_),
                       error))
              return false;
            records = seg.ple;
          }
          if (!Ple(l, session, segs[s].count, s_.res, records, error, nullptr,
                   true))
            return false;
        }
      }
      s_ = base;
      if (!HcMixBatch(l.hc_attn, base.res, normed, base.mixed, base.inject,
                      rows, error, xn_input, &mixed))
        return false;
      if (taps && !options_.dflash_hc_mean && il)
        CaptureDFlashTaps(il - 1, base.mixed, 0, rows);
      if (!ProjectBatchInputs(l, rows, error, false, mixed))
        return false;
      // As a one-session mixer plan's prefetch step: while the recurrence or
      // attention runs, warm the FFN mixer's down projection and this
      // layer's output projection (not under sparse attention). A vector
      // pass only (PrefetchWeights' row rule).
      if (mixer.recurrent ||
          std::ranges::none_of(
              std::span(segments).first(wide ? wide_rows.segments()
                                             : items.size()),
              [](const auto& seg) { return seg.pooled.sparse; }))
        PrefetchWeights(rows, &DecodeMixerDown(l.hc_ffn), kPrefetchMixerBytes,
                        mixer.recurrent ? &l.ssm_out : &l.attn_out,
                        kPrefetchOutputBytes);
      std::uint32_t gdn_active = 0;
      // Sessions' per-query attention rows, attended in one launch after
      // their programs. A wide pass's segments read the groups and rows the
      // earlier segments finish, so they attend in order.
      AttentionGather gather;
      for (std::size_t i = 0; i < items.size(); ++i) {
        const auto& item = items[i];
        auto& session = *item.session;
        const auto n = static_cast<std::uint32_t>(item.tokens.size());
        auto view = RowScratch(base, offsets[i]);
        const auto& layout = lora_pass_.plans->batch->layers[il];
        view.qg = base.qg + std::size_t{offsets[i]} * layout.query_stride;
        s_ = view;
        // Attention's own projections (the indexer) cover this session's
        // rows only.
        const LoraPassScope lora_session(*this, session);
        if (!session.CheckCancellation(nullptr)) {
          auto* output = mixer.recurrent ? s_.gdn_out : s_.ctx;
          const auto width =
              mixer.recurrent ? c.SsmValueDim() : c.AttentionQDim();
          if (!Check(hipMemsetAsync(output, 0,
                                    std::size_t{n} * width * sizeof(float),
                                    stream_),
                     error))
            return false;
          continue;
        }
        const auto recurrent = [&] {
          if (wide) {
            const auto segs = segments_of(i);
            const std::size_t conv_bytes =
                c.ConvHistoryElements() * sizeof(float);
            const auto& live = session.linear_[il];
            // Segment 0 reads the live state and stores its end to
            // wide_state_; middle segments run on wide_state_ in place; the
            // last reads wide_state_ and stores its end to the live state
            // (GdnChain::store/store_to), every segment also writing its
            // records. After the pass the live state holds all rows (a full
            // acceptance commits nothing), wide_state_ the last segment's
            // start, and wide_base_ (copied before the first layer) the state
            // before the pass: segment retention restores a shorter prefix from
            // those. FP16 state rounds once per segment boundary, as
            // consecutive verifications would; segment retention replays the
            // same chain.
            for (std::size_t s = 0; s < segs.size(); ++s) {
              s_ = RowScratch(base, segs[s].offset);
              auto state = live;
              if (s != 0) {
                // The live convolution history already holds the earlier
                // rows; keep it for a rollback to this segment's first row.
                auto& seg = wide_segments_[s - 1];
                if (!Check(hipMemcpyAsync(seg.conv_start[il], live.conv_state,
                                          conv_bytes, hipMemcpyDeviceToDevice,
                                          stream_),
                           error))
                  return false;
                state.state = wide_state_[il];
                state.state_snapshots = seg.state[il];
                state.conv_snapshots = seg.conv[il];
              }
              const GdnChain chain{.store = segs.size() > 1,
                                   .store_to = segs.size() == 1 ? nullptr
                                               : s == 0 ? wide_state_[il]
                                               : s + 1 < segs.size()
                                                   ? nullptr
                                                   : live.state};
              if (!LinearAttention(l, state, s_.mixed, s_.block_out,
                                   segs[s].count, true, error, true, false, {},
                                   chain))
                return false;
            }
          } else if (batch_gdn) {
            const auto& state = session.linear_[il];
            const auto [qkv, z] = layout.inputs_layout.Bind(view);
            batch_gdn_host_[il * kBatchSessions + i] = {
                qkv, z, view.alpha_beta, state.conv_state,
                // Short convolution saves history in registers, so each
                // request needs only its own token rows of staging.
                base.conv_scratch +
                    std::size_t{offsets[i]} * c.SsmConvChannels(),
                view.qn, view.kn, view.gdn_raw, state.state, view.gdn_out,
                item.provisional ? state.state_snapshots : RollbackRows{},
                item.provisional ? state.conv_snapshots : RollbackRows{}, n};
            gdn_active |= 1U << i;
          } else if (!LinearAttention(l, session.linear_[il], s_.mixed,
                                      s_.block_out, n, item.provisional, error,
                                      true, false)) {
            return false;
          }
          return true;
        };
        const auto attend = [&] {
          const auto segs = segments_of(i);
          auto& attention = session.attention_[il];
          for (std::size_t s = 0; s < segs.size(); ++s) {
            const auto& seg = segs[s];
            if (wide) {
              auto seg_view = RowScratch(base, seg.offset);
              seg_view.qg =
                  base.qg + std::size_t{seg.offset} * layout.query_stride;
              s_ = seg_view;
            }
            BatchCall call{*this, l, seg.count, error};
            call.session = &session;
            call.layer = il;
            call.start = seg.start;
            call.pool = seg.pooled.pool;
            call.position = &seg.control->position;
            call.first_block = &seg.control->blocks;
            call.sparse = seg.pooled.sparse;
            call.gather = wide ? nullptr : &gather;
            // Finish this group before the next verification segment reads
            // it.
            const bool finish = attention.kvarn_k && s + 1 < segs.size() &&
                                KvarnEndsGroup(seg.start + seg.count);
            if (!RunLayerPlan(lora_pass_.plans->batch->segment[finish], &call,
                              error))
              return false;
          }
          return true;
        };
        if (!mixer.Select(attend, recurrent))
          return false;
      }
      if (!AttendGathered(l, gather, base, error))
        return false;
      BatchCall call{*this, l, rows, error};
      call.base = &base;
      call.layer = il;
      call.sessions = items.size();
      call.max_tokens = max_tokens;
      call.active = gdn_active;
      if (!RunLayerPlan(
              lora_pass_.plans->batch->layers[il].finish[gdn_active != 0],
              &call, error))
        return false;
      if (abliteration_directions_ != nullptr)
        BatchRowTerms(items, offsets, base.block_out, il,
                      adapt::AbliterationPoint::kAttention, rows);
      return true;
    };
    // Each session's routed sum in the arithmetic its own decode pass adds
    // it with: consecutive sessions alike share one run. A pass of more than
    // kDecodeRows rows takes the matrix routes, whose rows differ from a
    // solo pass's anyway: one contracted sum.
    std::array<MoeSumRun, std::tuple_size_v<decltype(segments)>> sum_runs;
    const auto runs_at = [&](unsigned il) {
      if (rows > kDecodeRows)
        return std::span<const MoeSumRun>{};
      std::size_t count = 0;
      bool rounded_any = false;
      for (std::size_t i = 0; i < items.size(); ++i)
        for (const auto& seg : segments_of(i)) {
          const bool rounded =
              MoeSumJoinsMixer(*items[i].session, il, seg.count);
          rounded_any |= rounded;
          if (count && sum_runs[count - 1].rounded == rounded)
            sum_runs[count - 1].count += seg.count;
          else
            sum_runs[count++] = {seg.offset, seg.count, rounded};
        }
      return rounded_any ? std::span<const MoeSumRun>(sum_runs).first(count)
                         : std::span<const MoeSumRun>{};
    };
    const auto feed = [&](unsigned il) {
      const auto& l = layers[il];
      s_ = base;
      xn_input = CombineBatch(base.res, mixed.inject_parts, &l.hc_ffn, rows);
      if (!HcMixBatch(l.hc_ffn, base.res, true, base.mixed, base.inject, rows,
                      error, xn_input, &mixed))
        return false;
      if (!MoeBatch(l, base.mixed, base.block_out, rows, error, mixed,
                    runs_at(il)))
        return false;
      // The next layer's attention mixer follows the MoE epilogue, as in a
      // one-session pass.
      if (il + 1 < c.num_layers)
        PrefetchWeights(rows, &DecodeMixerDown(layers[il + 1].hc_attn),
                        kPrefetchMixerBytes);
      const DeviceMixer* next = il + 1 == c.num_layers ? &model_->hc_head()
                                : c.IsPleLayer(il + 1)
                                    ? nullptr
                                    : &layers[il + 1].hc_attn;
      s_ = base;
      if (abliteration_directions_ != nullptr)
        BatchRowTerms(items, offsets, base.block_out, il,
                      adapt::AbliterationPoint::kMlp, rows);
      xn_input = CombineBatch(base.res, mixed.inject_parts, next, rows);
      normed = next && !next->norm.empty();
      if (abliteration_directions_ != nullptr) {
        // Sessions with nonzero residual strengths project their post-layer
        // residual rows (every HC stream), then renormalize exactly those
        // rows for the next mixer; every other session keeps the norm the
        // combine wrote.
        const auto changed =
            BatchRowTerms(items, offsets, base.res, il,
                          adapt::AbliterationPoint::kResidual, rows);
        if (std::ranges::find(changed, true) != changed.end()) {
          // The head normalizes the residual itself (unnormed HcMixBatch).
          const bool renorm = normed && il + 1 < c.num_layers;
          for (std::size_t i = 0; renorm && i < items.size(); ++i)
            if (changed[i])
              RmsNormRows(base.res + std::size_t{offsets[i]} * c.HcDim(),
                          next->norm.f32(),
                          base.xn + std::size_t{offsets[i]} * c.HcDim(),
                          static_cast<std::uint32_t>(items[i].tokens.size()),
                          c.HcDim(), c.hc_count, c.rms_eps, stream_);
          // The combine's Q8_1 rows of xn (or of the residual it normed)
          // are stale now: the next mixer quantizes the changed rows.
          xn_input = {};
        }
      }
      if (detect)
        ScoreDetectors(il, base.res, 0, rows);
      if (taps && options_.dflash_hc_mean)
        CaptureDFlashTaps(il, base.res, 0, rows);
      return true;
    };
    PackedTrunk trunk{std::cref(mix), std::cref(feed)};
    if (!runtime_.Run(runtime_.programs().packed_decode.launches(), &trunk))
      return cancelled;
    for (std::size_t i = 0; i < items.size(); ++i) {
      const auto n = static_cast<std::uint32_t>(items[i].tokens.size());
      s_ = RowScratch(base, offsets[i]);
      if (items[i].session->Cancelled() || !items[i].session->mtp_enabled_)
        continue;
      // No base keeps these rows: past here a failed wide pass cannot be
      // undone (wide state restore).
      if (wide)
        wide->journal.clobbered = true;
      if (!Check(hipMemcpyAsync(
                     items[i].session->mtp_.target_hidden, s_.res,
                     static_cast<std::size_t>(n) * c.HcDim() * sizeof(float),
                     hipMemcpyDeviceToDevice, stream_),
                 error)) {
        return false;
      }
    }
    s_ = base;
    return HcMixBatch(model_->hc_head(), base.res, false, base.mixed, nullptr,
                      rows, error, {}, &mixed) &&
           DenseBatch(model_->output(), base.mixed, batch_logits_, rows, error,
                      mixed) &&
           HeadLoraRows(std::span(lora_spans.data(), items.size()), 0,
                        base.mixed, batch_logits_, rows, error) &&
           (!detect || DownloadDetectorScores(rows, error));
  };
  CountSync();
  if (!runtime_.RunPacked(
          s_, base,
          [&] {
            // The drain covers the pass's weight prefetches too.
            const PrefetchJoin join{this};
            return body();
          },
          [&](hipError_t status) { return Check(status, error); },
          work.drain_status))
    return false;
  for (std::size_t i = 0; i < items.size(); ++i) {
    if (diagnostics_active_ && items[i].provisional)
      cycle_diagnostics_.verify_rows += items[i].tokens.size();
    if (items[i].session->Cancelled())
      continue;
    if (detect && Detects(*items[i].session))
      KeepDetectorScores(*items[i].session, offsets[i],
                         static_cast<std::uint32_t>(items[i].tokens.size()),
                         items[i].session->position_, false);
    auto& session = *items[i].session;
    if (!writes[i].Resolve(items[i].tokens.size(), [&](auto) {
          if (session.kvarn_ && !session.kvarn_state_.Commit(session, error))
            return false;
          session.blocks_ = segments_of(i).back().pooled.after;
          return true;
        }))
      return false;
    if (c.ple_layer >= 0)
      ple.Publish(session, i);
  }
  batch_rows_ = rows;
  wide_rows_ = wide ? rows : 0;
  if (dflash_taps_ != nullptr && rows <= options_.dflash_rows &&
      std::any_of(items.begin(), items.end(), [](const auto& item) {
        return item.session->dflash_taps_;
      })) {
    dflash_tap_first_ = 0;
    dflash_tap_rows_ = rows;
  }
  work.drain = ple_pending_;
  return true;
}

bool Executor::SelectBatchLogits(std::uint32_t offset, std::uint32_t rows,
                                 float* logits, std::string* error) {
  const auto wide_rows =
      wide_lease_.owner ? wide_lease_.rows.count : wide_rows_;
  if (rows == 0 || rows > std::max(options_.max_logit_rows, wide_rows) ||
      offset > batch_rows_ || rows > batch_rows_ - offset) {
    return Fail(error, "logit rows outside the completed decode batch");
  }
  wide_rows_ = wide_rows;
  const std::size_t vocab = config().vocab_size;
  selected_logits_ = batch_logits_ + static_cast<std::size_t>(offset) * vocab;
  if (logits == nullptr)
    return true;
  DiagnosticPhase diagnostic(*this, DiagnosticStage::kResolve);
  Readback reads(*this);
  return reads.Rows(selected_logits_, rows, logits, error) &&
         reads.Flush(error);
}

}  // namespace gufo::models::qwen4exp::rocm
