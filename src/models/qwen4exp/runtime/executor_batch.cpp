#include <algorithm>
#include <array>
#include <limits>
#include <stdexcept>
#include <utility>

#include "src/kernels/rocm/recurrent/shape.hpp"
#include "src/models/qwen4exp/kernels/rocm/attention_launch.hpp"
#include "src/models/qwen4exp/mtp_sampling.hpp"
#include "src/models/qwen4exp/runtime/batch_plan.hpp"
#include "src/models/qwen4exp/runtime/executor_internal.hpp"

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

WeightType EmbeddingType(core::GgmlType type) {
  switch (type) {
    case core::GgmlType::kBF16:
      return WeightType::kBF16;
    case core::GgmlType::kF16:
      return WeightType::kF16;
    case core::GgmlType::kQ8_0:
      return WeightType::kQ8_0;
    case core::GgmlType::kF32:
      return WeightType::kF32;
    default:
      throw std::logic_error("unsupported qwen4exp embedding format");
  }
}

}  // namespace

struct Executor::BatchPlans {
  using Program = std::vector<core::plan::BoundLaunch>;
  struct Layer {
    std::vector<TermWeight> input_terms;
    Program inputs, finish[2];  // adapter terms; active batched recurrence
    Program moe[4];             // wide and supplied Q8 rows
    bool shared_gate{};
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
  // Mapped GDN descriptors of a multi-session batch (ForwardBatchImpl).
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

bool Executor::HcMixBatch(const DeviceMixer& m, const float* res, bool normed,
                          float* mixed, float* inject, std::uint32_t rows,
                          std::string* error, ConvertedRows xn,
                          HcMixed* mixed_rows) {
  const auto& c = config();
  if (mixed_rows)
    *mixed_rows = {};
  if (!normed) {
    xn = {};
    RmsNormRows(res, m.norm.f32(), s_.xn, rows, c.HcDim(), c.hc_count,
                c.rms_eps, stream_);
  }
  // The epilogues below also write the Q8_1 rows the following Q8_0
  // projections read, byte-identical to ::gufo::hip::ggml::PackRows: the HC up
  // projection's whenever it is Q8_0 (GGUF, and EXL3's q8/calibrated
  // mixers, as HcMix does), mixed's for GGUF only (an EXL3 model's
  // projections of mixed read FP32 or rotated rows).
  const auto q8t_fits = [&](std::uint32_t cols) {
    const auto padded = (rows + kDecodeRows - 1) / kDecodeRows * kDecodeRows;
    return ::gufo::hip::ggml::PackedRowsBytes(padded, static_cast<int>(cols)) <=
           Q8TiledBytes(scratch_rows_, model_->max_q8_cols());
  };
  const bool fused_down =
      format_.decode_mixer_copies && m.down.type == core::GgmlType::kF16 &&
      route::HcDownSiluF16Supported(c.hc_count, c.hc_low_rank, m.down.rows,
                                    m.down.cols);
  // An EXL3 model's down reads the Q8_0 copy the single-request route uses.
  const bool q8_down = format_.decode_mixer_copies && !m.down_q8.empty();
  const float scale = 1.0F / static_cast<float>(c.hc_count);
  bool up_done = false;
  if (fused_down && !q8_down) {
    HcDownSiluF16(m.down.data, s_.xn, s_.lo, rows, stream_, m.down.rows,
                  m.down.cols);
  } else {
    if (!DenseBatch(q8_down ? m.down_q8 : m.down, s_.xn, s_.lo, rows, error,
                    xn))
      return false;
    const std::uint32_t lo_q8_cols = static_cast<std::uint32_t>(
        ::gufo::hip::ggml::PackedRowsBytes(1, static_cast<int>(c.hc_low_rank)) /
        36 * 32);
    if (m.up.type == core::GgmlType::kQ8_0 && m.up.cols == c.hc_low_rank) {
      if (rows <= kDecodeRows &&
          SiluScaleQ8_1(s_.lo, scale, rows, c.hc_low_rank, lo_q8_cols,
                        s_.lo_q8_1, stream_)) {
        if (!Dense({stream_, exl3_}, m.up,
                   Q8Input{s_.lo, s_.lo_q8_1, rows, c.hc_low_rank}, s_.hc_gate,
                   error))
          return false;
        up_done = true;
      } else if (rows > kDecodeRows && q8t_fits(c.hc_low_rank) &&
                 SiluScaleQ8_1(s_.lo, scale, rows, c.hc_low_rank, lo_q8_cols,
                               s_.x_q8t, stream_)) {
        if (!DenseBatch(m.up, s_.lo, s_.hc_gate, rows, error, {.q8 = s_.x_q8t}))
          return false;
        up_done = true;
      }
    }
    if (!up_done)
      SiluScale(s_.lo, scale, std::size_t{rows} * c.hc_low_rank, stream_);
  }
  if (!up_done && !DenseBatch(m.up, s_.lo, s_.hc_gate, rows, error))
    return false;
  const bool fused_inject = inject != nullptr && !m.inject.empty() &&
                            m.inject.type == core::GgmlType::kF32;
  const bool separate_inject =
      inject != nullptr && !m.inject.empty() && !fused_inject;
  // Keep each row's scalar epilogue/reduction independently of the total
  // row count, including prompt replay and concatenated decode batches.
  // A separate inject projection requantizes xn into x_q8t, so wide rows
  // then leave mixed to its consumers' own quantization.
  void* mixed_q8 = nullptr;
  if (format_.batch_q8_rows && UnpaddedQ8(c.hidden_size)) {
    if (rows <= kDecodeRows)
      mixed_q8 = s_.mixed_q8_1;
    else if (!separate_inject && q8t_fits(c.hidden_size))
      mixed_q8 = s_.x_q8t;
  }
  HcMixEpilogue(s_.xn, s_.hc_gate, fused_inject ? m.inject.f32() : nullptr,
                mixed, inject, rows, c.hidden_size, c.hc_count, stream_,
                mixed_q8);
  if (mixed_rows)
    mixed_rows->q8 = mixed_q8;
  if (mixed_rows)
    mixed_rows->inject_parts = fused_inject ? HcInjectParts(c.hidden_size) : 1;
  if (separate_inject) {
    // Wide decode reuses the norm buffer for the up projection; narrow
    // decode keeps it in a dedicated Q8 row slot.
    if (!DenseBatch(m.inject, s_.xn, inject, rows, error,
                    rows <= kDecodeRows ? xn : ConvertedRows{}))
      return false;
  }
  return true;
}

ConvertedRows Executor::CombineBatch(float* res, unsigned parts,
                                     const float* gamma,
                                     std::uint32_t rows) const {
  const auto& c = config();
  // The combine also writes xn's Q8_1 rows for the next mixer's Q8_0 down
  // projection (upstream #1321): GGUF, and EXL3 when every trunk mixer has
  // its Q8_0 down copy (hc_down_q8_, which HcMixBatch then reads). The same
  // kernel as HcCombine's decode one, so xn keeps its bits.
  if (gamma != nullptr && (format_.batch_q8_rows || hc_down_q8_) &&
      UnpaddedQ8(c.HcDim())) {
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

  const float* x{};
  float* out{};
  bool shared_fused{};
  bool MoeLayer() {
    return e.Moe(l, x, out, rows, error, false, false, nullptr, nullptr, mixed);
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
    if (!::gufo::hip::ggml::ProjectPacked(
            ::gufo::core::GgmlType::kQ8_0, up.data, l.shexp_gate.data, mixed.q8,
            e.s_.shexp_up, up.rows, rows, up.cols, e.stream_))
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
  bool ExpertGate() {
    const auto& c = e.config();
    return ::gufo::hip::ggml::ProjectIndexed(
               l.ffn_gate_exps.type, l.ffn_gate_exps.data, l.ffn_up_exps.data,
               x, e.s_.gate_e, nullptr, c.expert_ff, c.hidden_size,
               ::gufo::hip::ggml::ExpertRows(rows, c.num_experts,
                                             c.num_experts_used, e.s_.ids),
               ::gufo::hip::ggml::Input::kF32, e.stream_) ||
           Fail(error, "batched routed gate failed");
  }
  bool ExpertDown() {
    const auto& c = e.config();
    return ::gufo::hip::ggml::ProjectIndexed(
               l.ffn_down_exps.type, l.ffn_down_exps.data, nullptr, e.s_.gate_e,
               e.s_.down_e, nullptr, c.hidden_size, c.expert_ff,
               ::gufo::hip::ggml::ExpertRows(rows * c.num_experts_used,
                                             c.num_experts, 1, e.s_.ids),
               ::gufo::hip::ggml::Input::kF32, e.stream_) ||
           Fail(error, "batched routed down failed");
  }
  void Sum() {
    const auto& c = e.config();
    MoeEpilogue(e.s_.down_e, e.s_.weights, e.s_.shexp_out,
                e.s_.router + c.num_experts, c.num_experts + 1, out, rows,
                c.num_experts_used, c.hidden_size, e.stream_);
  }

  template<auto W, auto Y>
  bool Project() {
    return e.DenseBatchImpl(l.*W, e.s_.mixed, e.s_.*Y, rows, error, mixed);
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
                       session->max_context_, sparse, error, false, true,
                       false);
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
               c.ssm_num_k_heads, c.ssm_num_v_heads, c.rms_eps, e.stream_,
               e.format_.stable_conv, e.options_.recurrent_state) ||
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
                 grouped = l.attn_q.exl3 != nullptr;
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
      bind(
          route::kRecurrentInputs, packed, l.ssm_qkv.exl3 != nullptr,
          terms & (route::kSsmInputTerms | route::kAlphaTerms), {"gdn"},
          {{"packed",
            FamilyKernel<&B::Project<&DeviceLayer::ssm_in, &Scratch::qkvz>>},
           {"grouped", FamilyKernel<&B::GroupGdn>},
           {"first",
            FamilyKernel<&B::Project<&DeviceLayer::ssm_qkv, &Scratch::qkv>>},
           {"second",
            FamilyKernel<&B::Project<&DeviceLayer::ssm_gate, &Scratch::z>>},
           {"alpha_beta", FamilyKernel<&B::Project<&DeviceLayer::ssm_alpha_beta,
                                                   &Scratch::alpha_beta>>},
           {"terms", packed ? FamilyKernel<&B::GdnTerms<true>>
                            : FamilyKernel<&B::GdnTerms<false>>},
           {"recurrence", FamilyKernel<&B::Recurrence>},
           {"output",
            FamilyKernel<
                &B::ProjectOutput<&DeviceLayer::ssm_out, &Scratch::gdn_out>>}});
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
        {"routed_gate", FamilyKernel<&B::ExpertGate>},
        {"routed_down", FamilyKernel<&B::ExpertDown>},
        {"sum", FamilyKernel<&B::Sum>},
        {"expert_slabs", FamilyKernel<&B::ExpertSlabs<false>>}};
    const bool pair = l.shexp_up.type == GgmlType::kQ8_0 &&
                      l.shexp_gate.type == GgmlType::kQ8_0 &&
                      l.shexp_up.rows == l.shexp_gate.rows &&
                      l.shexp_up.cols == l.shexp_gate.cols;
    const bool q4 = l.ffn_gate_exps.type == GgmlType::kQ4_K &&
                    l.ffn_up_exps.type == GgmlType::kQ4_K;
    const bool router_q8 = !l.router.exl3 && l.router.type == GgmlType::kQ8_0;
    for (unsigned key = 0; key < std::size(plans.moe); ++key) {
      const bool serial = l.ffn_gate_exps.exl3 || !(key & 1);
      const bool gated = pair && plans.shared_gate;
      plans.moe[key] =
          BuildPlan(route::BatchMoe(serial, gated || router_q8, gated,
                                    q4 && !(terms & route::kExpertTerms),
                                    key & 2, router_q8),
                    moe_kernels);
    }
    cache->layers.push_back(std::move(plans));
  };
  for (const auto block : c.Decoder().Layers())
    add_layer(model_->layers()[block.position.layer], block.mixer);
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
    cache->mtp_cache_supported = packed || (l.attn_k.exl3 && l.attn_v.exl3);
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
    if (format_.exl3_weights)
      cache->kv_basis =
          std::size_t{l.attn_q.rows} + l.attn_k.rows + l.attn_v.rows;
    const bool split = !packed && format_.exl3_weights &&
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
          ->mtp_store[project_index][pos + rows > config().indexer_top_k],
      &call, error);
}

bool Executor::ProjectMtpTail(const DeviceLayer& l, std::uint32_t rows,
                              std::string* error) {
  BatchCall call{*this, l, rows, error};
  return RunLayerPlan(lora_pass_.plans->batch->mtp_single_tail, &call, error);
}

namespace {
template<class Scratch, class Work>
bool RunBatchPass(hipStream_t stream, Scratch& live, const Scratch& base,
                  Work work, std::string* error) {
  bool ok = false;
  try {
    ok = work();
  } catch (...) {
    (void)hipStreamSynchronize(stream);
    live = base;
    throw;
  }
  const auto status = hipStreamSynchronize(stream);
  live = base;
  return ok && Check(status, error);
}
}  // namespace

struct Executor::MtpBatchPass {
  Executor& e;
  std::span<const MtpBatchItem> items;
  std::span<const unsigned> offsets, final_rows;
  std::span<LoraPassSpan> lora_spans;
  const Scratch& base;
  unsigned rows;
  bool cache_only;
  std::string* error;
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
    if (!Check(hipMemcpyAsync(base.tokens, e.tokens_host_,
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
      if (!Check(hipMemcpyAsync(session.control_, e.batch_controls_ + i,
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
      ++session.mutation_epoch_;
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
      ++session.mutation_epoch_;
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
    auto xn_input = e.CombineBatch(tail.mtp_res, mixed.inject_parts,
                                   l.hc_ffn.norm.f32(), tail_rows);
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
          !e.DraftPrefixQ4K(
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
    // are its isolated e.DraftPrefixQ4K's: a batch member matches its
    // isolated session), else the head's own prefix rows. Five to eight
    // rows run as two 4-token planes of the copy.
    if (!(e.model_->has_draft_copy()
              ? e.DraftPrefixQ4K(base.mixed, staged, error, subset_rows)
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
    for (std::uint32_t i = 0; i < n; ++i) {
      if (!items[i].session->CheckCancellation(nullptr))
        continue;
      const auto rows = rows_of(i);
      const std::int32_t* table =
          slot[i] < subset_rows ? items[i].session->mtp_.draft_ids : nullptr;
      const auto count = std::min<std::size_t>(rows, kMtpCandidates);
      if (items[i].output.candidates == nullptr) {
        Argmax(logits_of(i), s_.mtp_argmax, s_.mtp_token, 1, rows, e.stream_);
        if (table != nullptr)
          RemapDraftIds(reinterpret_cast<std::uint32_t*>(s_.mtp_token), 1,
                        static_cast<std::uint32_t>(prefix), table,
                        kMtpDraftExtraRows, e.stream_);
        if (!Check(hipMemcpyAsync(e.batch_candidates_host_[i].ids.data(),
                                  s_.mtp_token, sizeof(std::int32_t),
                                  hipMemcpyDeviceToHost, e.stream_),
                   error))
          return false;
        continue;
      }
      MtpTopCandidates(logits_of(i), s_.mtp_ids, s_.mtp_scratch_ids,
                       s_.mtp_scores, rows, e.stream_);
      if (table != nullptr)
        RemapDraftIds(s_.mtp_ids, static_cast<std::uint32_t>(count),
                      static_cast<std::uint32_t>(prefix), table,
                      kMtpDraftExtraRows, e.stream_);
      if (!Check(hipMemcpyAsync(e.batch_candidates_host_ + i, s_.mtp_ids,
                                offsetof(MtpCandidateLogits, logits) +
                                    count * sizeof(float),
                                hipMemcpyDeviceToHost, e.stream_),
                 error)) {
        return false;
      }
      e.batch_candidates_host_[i].size = count;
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
      const bool trellis_subset = key == 2 && format_.exl3_weights;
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

bool Executor::MtpForwardBatch(std::span<const MtpBatchItem> items,
                               std::string* error) {
  DiagnosticPhase diagnostic(
      *this,
      diagnostics_active_ &&
              std::ranges::all_of(
                  items, [](const auto& item) { return item.hidden_row >= 0; })
          ? DiagnosticStage::kCatchUp
          : DiagnosticStage::kDraft);
  const Config& c = config();
  if (!has_mtp() || items.empty() || items.size() > kBatchSessions) {
    return Fail(error, "invalid MTP body batch");
  }
  std::array<std::uint32_t, kBatchSessions> offsets{};
  std::array<std::uint32_t, kBatchSessions> final_rows{};
  std::uint32_t rows = 0;
  for (std::size_t i = 0; i < items.size(); ++i) {
    const auto& item = items[i];
    const auto n = item.tokens.size();
    if (item.session == nullptr || item.session->owner_ != this ||
        !item.session->mtp_enabled_ || n == 0 || n > kDecodeRows ||
        (item.hidden_row < 0 &&
         (n != 1 || !item.session->mtp_.residual_valid || item.kv_only)) ||
        (item.hidden_row >= 0 &&
         static_cast<std::uint32_t>(item.hidden_row) + n >
             options_.max_speculative) ||
        item.session->mtp_.position + n > item.session->max_context_) {
      return Fail(error, "invalid MTP body request");
    }
    for (std::size_t j = 0; j < i; ++j) {
      if (items[j].session == item.session)
        return Fail(error, "MTP body requests must be independent");
    }
    for (const auto token : item.tokens) {
      if (token < 0 || static_cast<std::uint32_t>(token) >= c.vocab_size)
        return Fail(error, "MTP token out of range");
    }
    offsets[i] = rows;
    rows += n;
    final_rows[i] = rows - 1;
  }
  if (rows > scratch_rows_)
    return Fail(error, "MTP body batch exceeds executor capacity");
  const bool adapted = items.front().session->HasBodyTerms();
  const auto next = std::ranges::find_if(items, [&](const auto& item) {
    return item.session->HasBodyTerms() != adapted;
  });
  if (next != items.end()) {
    const auto count = static_cast<std::size_t>(next - items.begin());
    return MtpForwardBatch(items.first(count), error) &&
           MtpForwardBatch(items.subspan(count), error);
  }
  const bool kv_route = MtpCacheSupported();
  const auto kv_only_items = static_cast<std::size_t>(std::ranges::count_if(
      items, [](const auto& item) { return item.kv_only; }));
  if (kv_only_items >= 2 && kv_only_items != items.size())
    mixed_kv_only_cohorts_.fetch_add(1, std::memory_order_relaxed);
  if (kv_route && kv_only_items != 0 && kv_only_items != items.size()) {
    // A session catching up only its draft KV takes the KV-only route
    // whatever its peers do, so its rows match a step it runs alone. The
    // mixed cohort runs as two sub-batches; each synchronizes its stream
    // before the next reuses the pinned token and control buffers.
    std::array<MtpBatchItem, kBatchSessions> split{};
    std::ranges::partition_copy(items, split.begin(),
                                split.begin() + kv_only_items,
                                [](const auto& item) { return item.kv_only; });
    return MtpForwardBatch(std::span(split.data(), kv_only_items), error) &&
           MtpForwardBatch(std::span(split.data() + kv_only_items,
                                     items.size() - kv_only_items),
                           error);
  }
  if (!AnyActive(items))
    return true;
  if (items.size() == 1) {
    const auto& item = items.front();
    return MtpForward(*item.session, item.tokens, item.hidden_row,
                      {.kv_only = item.kv_only}, error);
  }
  for (const auto& item : items) {
    auto& session = *item.session;
    if (!session.Cancelled()) {
      const auto end = session.mtp_.position +
                       static_cast<std::uint32_t>(item.tokens.size());
      session.EnsureKvRows(end);
      if (!session.continuation_hooks_)
        continue;
      session.continuation_hooks_->BeforeWrite(
          true, session.mtp_.position, end, session.mtp_.blocks,
          PooledBlocksAt(c, end, session.mtp_.blocks).after);
    }
  }
  for (const auto& item : items)
    if (!item.session->Cancelled())
      item.session->PreserveSnapshots(item.session->position_,
                                      item.session->mtp_.position);
  if (!AllocateBatch(error)) {
    return false;
  }
  for (std::size_t i = 0; i < items.size(); ++i) {
    const auto& item = items[i];
    const auto& session = *item.session;
    batch_controls_[i] = {session.position_, session.blocks_,
                          session.mtp_.position, item.hidden_row,
                          session.mtp_.blocks};
    std::copy(item.tokens.begin(), item.tokens.end(),
              tokens_host_ + offsets[i]);
  }
  const Scratch base = s_;
  // A mixed cohort was split above, so every row shares one route.
  const bool cache_only = kv_route && kv_only_items == items.size();
  const auto body = [&]() {
    if (!AnyActive(items))
      return true;
    // Each session's LoRA hooks over its rows of the MTP block.
    std::array<LoraPassSpan, kBatchSessions> lora_spans{};
    for (std::size_t i = 0; i < items.size(); ++i)
      lora_spans[i] = {
          offsets[i] + static_cast<std::uint32_t>(items[i].tokens.size()),
          items[i].session->lora_words_.get()};
    const LoraPassScope lora_scope(*this,
                                   std::span(lora_spans.data(), items.size()),
                                   BatchHasBodyTerms(items));
    MtpBatchPass pass{*this, items, offsets,    final_rows, lora_spans,
                      base,  rows,  cache_only, error};
    return core::plan::ExecutePlan(mtp_batch_plans_[cache_only], &pass);
  };
  if (!RunBatchPass(stream_, s_, base, body, error))
    return false;
  for (const auto& item : items) {
    if (item.session->Cancelled())
      continue;
    item.session->mtp_.position += item.tokens.size();
    if (diagnostics_active_ && item.hidden_row >= 0)
      cycle_diagnostics_.catch_up_rows += item.tokens.size();
    item.session->mtp_.residual_valid = !item.kv_only;
    item.session->mtp_.blocks = PooledBlocksAt(c, item.session->mtp_.position,
                                               item.session->mtp_.blocks)
                                    .after;
  }
  return true;
}

bool Executor::MtpHeads(std::span<const MtpHeadItem> items,
                        std::string* error) {
  DiagnosticPhase diagnostic(*this, DiagnosticStage::kHead);
  selected_logits_ = nullptr;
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
                   error) ||
          !Check(hipStreamSynchronize(stream_), error)) {
        return false;
      }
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
  std::array<std::uint32_t, kBatchSessions> slot{};
  std::uint32_t subset_rows = 0;
  for (std::uint32_t i = 0; i < n; ++i)
    subset_rows +=
        UseDraftSubset(*items[i].session, items[i].output.draft_subset);
  // The prefix projection lands in the buffer's tail, then moves to its rows.
  if (subset_rows != 0 &&
      subset_rows * (kSmall + prefix) + (n - subset_rows) * vocab >
          kBatchSessions * vocab)
    subset_rows = 0;
  const bool mixed = subset_rows != 0 && subset_rows != n;
  for (std::uint32_t i = 0, a = 0, b = subset_rows; i < n; ++i)
    slot[i] = subset_rows != 0 && UseDraftSubset(*items[i].session,
                                                 items[i].output.draft_subset)
                  ? a++
                  : b++;
  if (diagnostics_active_ && format_.exl3_weights &&
      (mixed || subset_rows == 0))
    cycle_diagnostics_.head_segments += (vocab + 127) / 128;
  const Scratch base = s_;
  const auto body = [&] {
    if (!AnyActive(items))
      return true;
    MtpHeadPass pass{*this, items, base, slot, subset_rows, error};
    const unsigned key = mixed ? 1 : subset_rows ? 2 : 0;
    return core::plan::ExecutePlan(mtp_head_plans_[key], &pass);
  };
  if (!RunBatchPass(stream_, s_, base, body, error))
    return false;
  for (std::size_t i = 0; i < items.size(); ++i) {
    if (items[i].session->Cancelled())
      continue;
    if (items[i].output.token != nullptr)
      *items[i].output.token = batch_candidates_host_[i].ids[0];
    if (items[i].output.candidates != nullptr)
      *items[i].output.candidates = batch_candidates_host_[i];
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
                        unsigned rows, std::string* error,
                        ConvertedRows mixed) {
  const auto& plan = lora_pass_.plans->batch->layers[LayerIndex(l)];
  const unsigned key =
      unsigned(rows > kDecodeRows) | unsigned(mixed.q8 != nullptr) * 2;
  BatchCall call{*this, l, rows, error};
  call.x = x;
  call.out = out;
  call.mixed = mixed;
  call.shared_fused = plan.shared_gate;
  return RunLayerPlan(plan.moe[key], &call, error);
}

std::array<bool, kBatchSessions> Executor::BatchRowTerms(
    std::span<const BatchItem> items, std::span<const unsigned> offsets,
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

bool Executor::ForwardBatch(std::span<const BatchItem> items,
                            std::string* error) {
  return ForwardBatchImpl(items, nullptr, error);
}

bool Executor::ForwardWide(Session& session,
                           std::span<const std::int32_t> tokens,
                           std::string* error) {
  const BatchItem item{&session, tokens, true};
  // A pass that fails, throws or is cancelled puts the session back where it
  // was (UndoWidePass): the bases ForwardBatchImpl takes before its first
  // layer restore every recurrent state and history it may have advanced;
  // positions only advance on success. Should the undo itself fail, the
  // layers' states are mixed (some at the end of their segments, some
  // untouched) and the session refuses commits and rollbacks until a reset
  // or restore (DropGdnChain).
  session.wide_pass_undone_ = false;
  WideProgress progress;
  const std::uint64_t epoch = session.mutation_epoch_;
  const NgramHistory ngram = session.ngram_;
  const auto undo = [&](std::string* undo_error) {
    // Nothing of this pass touched the session before its batch began
    // (mutation_epoch_): what ran before (a pending batch's commit) stays.
    if (session.mutation_epoch_ == epoch ||
        UndoWidePass(session, ngram, progress, undo_error)) {
      session.wide_pass_undone_ = true;
      return;
    }
    if (progress.gdn_written) {
      const std::lock_guard lock(session.chain_.mutex);
      session.chain_.broken = true;
    }
  };
  bool ok = false;
  try {
    ok = ForwardBatchImpl(std::span(&item, 1), &progress, error);
  } catch (...) {
    undo(nullptr);
    throw;
  }
  if (ok && !session.Cancelled())
    return true;
  std::string undo_error;
  undo(&undo_error);
  if (ok)  // cancelled: the pass skipped its remaining layers
    (void)session.CheckCancellation(error);
  else if (!session.wide_pass_undone_ && !undo_error.empty() &&
           error != nullptr)
    *error += "; " + undo_error;
  return false;
}

bool Executor::ForwardBatchImpl(std::span<const BatchItem> items,
                                WideProgress* wide, std::string* error) {
  static_assert(kWideSegmentRows == kDecodeRows);
  DiagnosticPhase diagnostic(*this, DiagnosticStage::kTarget);
  selected_logits_ = nullptr;
  wide_rows_ = 0;
  dflash_tap_rows_ = 0;
  const Config& c = config();
  if (items.empty() || items.size() > kBatchSessions ||
      (wide && items.size() != 1)) {
    return Fail(error, "decode batch must contain 1..8 sessions");
  }
  std::array<std::uint32_t, kBatchSessions> offsets{};
  std::array<bool, kBatchSessions> sparse{};
  std::array<std::uint32_t, kBatchSessions> complete{};
  std::uint32_t rows = 0;
  std::uint32_t max_tokens = 0;
  for (std::size_t i = 0; i < items.size(); ++i) {
    const auto& item = items[i];
    if (item.session == nullptr || item.session->owner_ != this ||
        item.tokens.empty() ||
        (wide ? item.tokens.size() > max_copy_rows() ||
                    item.tokens.size() <= kDecodeRows || !item.speculative ||
                    !item.session->mtp_enabled_
              : item.tokens.size() > kDecodeRows ||
                    item.tokens.size() > options_.max_logit_rows ||
                    (item.speculative &&
                     item.tokens.size() > options_.max_speculative)) ||
        item.session->position_ + item.tokens.size() >
            item.session->max_context_) {
      return Fail(error, "invalid session or chain in decode batch");
    }
    for (std::size_t j = 0; j < i; ++j) {
      if (items[j].session == item.session) {
        return Fail(error, "decode batch contains a duplicate session");
      }
    }
    for (const auto token : item.tokens) {
      if (token < 0 || static_cast<std::uint32_t>(token) >= c.vocab_size) {
        return Fail(error, "token out of range");
      }
    }
    offsets[i] = rows;
    rows += static_cast<std::uint32_t>(item.tokens.size());
    max_tokens =
        std::max(max_tokens, static_cast<std::uint32_t>(item.tokens.size()));
    const auto pooled =
        PooledBlocksAt(c,
                       item.session->position_ +
                           static_cast<std::uint32_t>(item.tokens.size()),
                       item.session->blocks_);
    sparse[i] = pooled.sparse;
    complete[i] = pooled.complete;
  }
  if (rows > scratch_rows_) {
    return Fail(error, "decode batch exceeds executor capacity");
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
    if (!session.Cancelled()) {
      const auto end =
          session.position_ + static_cast<std::uint32_t>(item.tokens.size());
      session.EnsureKvRows(end);
      if (!session.continuation_hooks_)
        continue;
      session.continuation_hooks_->BeforeWrite(
          false, session.position_, end, session.blocks_,
          PooledBlocksAt(c, end, session.blocks_).after);
    }
  }
  // A chain stored below (MaterializeGdn on the stream) must be complete
  // before anything returns: a later reader of an emptied chain copies the
  // states on other streams.
  struct ChainDrain {
    hipStream_t stream;
    ~ChainDrain() { (void)hipStreamSynchronize(stream); }
  } chain_drain{stream_};
  for (const auto& item : items) {
    if (!item.session->Cancelled())
      item.session->PreserveSnapshots(item.session->position_,
                                      item.session->mtp_.position);
    // These passes read the recurrent states as they are: store a chain
    // first (GdnChainWords; ordered on the stream before the pass).
    if (!CommitPendingSpeculation(*item.session, error) ||
        !MaterializeGdn(*item.session, error, MaterializeOn::kStream) ||
        (item.speculative &&
         !EnsureRollback(
             *item.session,
             static_cast<std::uint32_t>(
                 std::min<std::size_t>(item.tokens.size(), kDecodeRows) - 1),
             error)))
      return false;
    if (item.session->kvarn_ && !item.session->Cancelled() &&
        !PlanKvarn(*item.session, item.session->position_,
                   static_cast<std::uint32_t>(item.tokens.size()), error))
      return false;
  }
  // A wide chain's later segments roll back through executor-owned rows.
  const auto segment_count =
      wide ? (static_cast<std::uint32_t>(items[0].tokens.size()) + kDecodeRows -
              1) /
                 kDecodeRows
           : 1U;
  if (wide) {
    auto& session = *items[0].session;
    if (session.ngram_snapshots_.size() < items[0].tokens.size() - 1)
      session.ngram_snapshots_.resize(items[0].tokens.size() - 1);
    if (!EnsureWideSegments(segment_count - 1, error))
      return false;
  }
  // Segments of one item: rows [offset, offset + count) start at position
  // `start` with `blocks` pooled indexer blocks, exactly as consecutive
  // verification passes of at most kDecodeRows would.
  struct Segment {
    std::uint32_t offset, count, start, blocks;
    bool sparse;
    std::uint32_t complete;
    const std::uint32_t* position;
    const std::uint32_t* first_block;
  };
  const auto segments_of = [&](std::size_t i) {
    std::array<Segment, kWideRows / kDecodeRows> out{};
    std::size_t used = 0;
    auto& session = *items[i].session;
    const auto n = static_cast<std::uint32_t>(items[i].tokens.size());
    if (!wide) {
      out[used++] = {offsets[i],
                     n,
                     session.position_,
                     session.blocks_,
                     sparse[i],
                     complete[i],
                     &session.control_->position,
                     &session.control_->blocks};
      return std::pair(out, used);
    }
    std::uint32_t blocks = session.blocks_;
    for (std::uint32_t first = 0, s = 0; first < n; first += kDecodeRows, ++s) {
      const auto count = std::min(kDecodeRows, n - first);
      const auto start = session.position_ + first;
      const auto end = start + count;
      const auto seg = PooledBlocksAt(c, end, blocks);
      const bool seg_sparse = seg.sparse;
      const auto seg_complete = seg.complete;
      auto* control = s == 0 ? session.control_ : wide_controls_ + s;
      out[used++] = {offsets[i] + first,
                     count,
                     start,
                     blocks,
                     seg_sparse,
                     seg_complete,
                     &control->position,
                     &control->blocks};
      if (seg_sparse)
        blocks = seg_complete;
    }
    return std::pair(out, used);
  };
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
  ngram_owners_.clear();
  for (std::size_t i = 0; i < items.size(); ++i) {
    const auto& item = items[i];
    auto& session = *item.session;
    ++session.mutation_epoch_;
    session.spec_base_ = session.position_;
    session.segmented_speculation_ = wide;
    session.spec_tokens_ = item.speculative ? item.tokens.size() : 0;
    // The pending wide batch's rows are the executor's from here on, also
    // when the pass below fails (RollbackWide still owns them).
    if (wide)
      wide_owner_ = &session;
    batch_controls_[i] = {session.position_,     session.blocks_,
                          session.mtp_.position, -1,
                          session.mtp_.blocks,   {}};
    std::copy(item.tokens.begin(), item.tokens.end(),
              tokens_host_ + offsets[i]);
    if (c.ple_layer >= 0) {
      ngram_owners_.push_back(
          {item.tokens.size() * c.ple_heads, &session.ngram_counters_});
      for (std::size_t t = 0; t < item.tokens.size(); ++t) {
        HashNgramRows(
            c, session.ngram_, item.tokens.subspan(t, 1),
            std::span(host_rows_)
                .subspan((offsets[i] + t) * c.ple_heads, c.ple_heads));
        if (item.speculative && t + 1 < item.tokens.size()) {
          session.ngram_snapshots_[t] = session.ngram_;
        }
      }
    }
  }
  if (c.ple_layer >= 0) {
    if (ngram_ == nullptr ||
        !ngram_->StartRead(std::span(host_rows_).first(rows * c.ple_heads),
                           std::span(host_emb_, static_cast<std::size_t>(rows) *
                                                    c.PleEmbeddingDim()),
                           ngram_owners_)) {
      return Fail(error, "batched n-gram read could not start");
    }
    ple_pending_ = true;
  }

  const Scratch base = s_;
  // Detectors score every row of the batch when any session detects; each
  // detecting session keeps its own rows (as a single-session pass would).
  const bool detect = std::ranges::any_of(
      items, [&](const BatchItem& item) { return Detects(*item.session); });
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
      // The pre-pass recurrent states and histories, for RollbackWide and a
      // failed or cancelled pass (UndoWidePass): one launch (a state copy
      // and its history copy per layer), plus the PLE history.
      const auto& session = *items[0].session;
      const std::size_t conv_elems = c.ConvHistoryElements();
      const auto bases = session.GatherGdnLayers(
          stream_, error, [&](auto& entry, std::size_t il, const auto& l) {
            entry = {
                wide_base_[il], l.state, {}, wide_conv_base_[il], l.conv_state};
          });
      if (!bases)
        return false;
      RestoreGdnLayers(*bases, options_.recurrent_state, 0, 1,
                       c.ssm_num_k_heads, c.ssm_num_v_heads, conv_elems,
                       stream_);
      if (!Check(hipGetLastError(), error) ||
          (session.ple_history_ != nullptr &&
           !Check(hipMemcpyAsync(wide_ple_base_, session.ple_history_,
                                 std::size_t{c.PleConvHistory()} * c.HcDim() *
                                     sizeof(float),
                                 hipMemcpyDeviceToDevice, stream_),
                  error)))
        return false;
      wide->bases_taken = true;
      // Later segments read their own positions; their controls stage in
      // the batch slots a single-session pass leaves unused.
      const auto [segs, count] = segments_of(0);
      for (std::size_t s = 1; s < count; ++s) {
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
    if (!Check(hipMemcpyAsync(base.tokens, tokens_host_,
                              rows * sizeof(std::int32_t),
                              hipMemcpyHostToDevice, stream_),
               error)) {
      return false;
    }
    EmbedTokens(model_->token_embd().data,
                EmbeddingType(model_->token_embd().type), base.tokens, base.res,
                rows, c.hidden_size, c.hc_count, stream_);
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
    for (const auto block : c.Decoder().Layers()) {
      const auto il = block.position.layer;
      if (!AnyActive(items))
        return true;
      const auto& l = layers[il];
      const auto mix = [&](families::decoder::Mixer mixer) {
        if (c.IsPleLayer(il) && !WaitPle(error))
          return false;
        for (std::size_t i = 0; i < items.size(); ++i) {
          const auto& item = items[i];
          if (item.session->Cancelled() || !c.IsPleLayer(il))
            continue;
          auto& session = *item.session;
          const auto [segs, count] = segments_of(i);
          for (std::size_t s = 0; s < count; ++s) {
            s_ = RowScratch(base, segs[s].offset);
            bool ok = true;
            if (s == 0) {
              ok = Ple(l, session, segs[s].count, s_.res, item.speculative,
                       error, true);
            } else {
              // The segment starts from the history the previous one left;
              // keep it for a rollback to this segment's first row.
              auto& seg = wide_segments_[s - 1];
              if (!Check(hipMemcpyAsync(seg.ple_start, session.ple_history_,
                                        std::size_t{c.PleConvHistory()} *
                                            c.HcDim() * sizeof(float),
                                        hipMemcpyDeviceToDevice, stream_),
                         error))
                return false;
              std::swap(session.ple_snapshots_, seg.ple);
              ok = Ple(l, session, segs[s].count, s_.res, true, error, true);
              std::swap(session.ple_snapshots_, seg.ple);
            }
            if (!ok)
              return false;
          }
        }
        s_ = base;
        if (!HcMixBatch(l.hc_attn, base.res, normed, base.mixed, base.inject,
                        rows, error, xn_input, &mixed))
          return false;
        if (!ProjectBatchInputs(l, rows, error, false, mixed))
          return false;
        std::uint32_t gdn_active = 0;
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
              const auto [segs, count] = segments_of(i);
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
              // before the pass: RollbackWide restores a shorter prefix from
              // those. FP16 state rounds once per segment boundary, as
              // consecutive verifications would; RollbackWide replays the same
              // chain.
              for (std::size_t s = 0; s < count; ++s) {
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
                wide->gdn_written = true;
                const GdnChain chain{.store = count > 1,
                                     .store_to = count == 1 ? nullptr
                                                 : s == 0   ? wide_state_[il]
                                                 : s + 1 < count ? nullptr
                                                                 : live.state};
                if (!LinearAttention(l, state, s_.mixed, s_.block_out,
                                     segs[s].count, true, error, true, false,
                                     {}, chain))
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
                  item.speculative ? state.state_snapshots : RollbackRows{},
                  item.speculative ? state.conv_snapshots : RollbackRows{}, n};
              gdn_active |= 1U << i;
            } else if (!LinearAttention(l, session.linear_[il], s_.mixed,
                                        s_.block_out, n, item.speculative,
                                        error, true, false)) {
              return false;
            }
            return true;
          };
          const auto attend = [&] {
            const auto [segs, count] = segments_of(i);
            auto& attention = session.attention_[il];
            for (std::size_t s = 0; s < count; ++s) {
              const auto& seg = segs[s];
              if (wide) {
                auto seg_view = RowScratch(base, seg.offset);
                seg_view.qg =
                    base.qg + std::size_t{seg.offset} * layout.query_stride;
                s_ = seg_view;
              }
              const auto pool = seg.sparse && seg.complete > seg.blocks
                                    ? seg.complete - seg.blocks
                                    : 0;
              BatchCall call{*this, l, seg.count, error};
              call.session = &session;
              call.layer = il;
              call.start = seg.start;
              call.pool = pool;
              call.position = seg.position;
              call.first_block = seg.first_block;
              call.sparse = seg.sparse;
              // Finish this group before the next verification segment reads
              // it.
              const bool finish = attention.kvarn_k && s + 1 < count &&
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
      const auto feed = [&](families::decoder::HyperExperts) {
        xn_input = CombineBatch(base.res, mixed.inject_parts,
                                l.hc_ffn.norm.f32(), rows);
        if (!HcMixBatch(l.hc_ffn, base.res, true, base.mixed, base.inject, rows,
                        error, xn_input, &mixed))
          return false;
        if (!MoeBatch(l, base.mixed, base.block_out, rows, error, mixed))
          return false;
        const float* next_norm =
            il + 1 < c.num_layers
                ? (c.IsPleLayer(il + 1) ? nullptr
                                        : layers[il + 1].hc_attn.norm.f32())
                : model_->hc_head().norm.f32();
        s_ = base;
        if (abliteration_directions_ != nullptr)
          BatchRowTerms(items, offsets, base.block_out, il,
                        adapt::AbliterationPoint::kMlp, rows);
        xn_input = CombineBatch(base.res, mixed.inject_parts, next_norm, rows);
        normed = next_norm != nullptr;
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
                            next_norm,
                            base.xn + std::size_t{offsets[i]} * c.HcDim(),
                            static_cast<std::uint32_t>(items[i].tokens.size()),
                            c.HcDim(), c.hc_count, c.rms_eps, stream_);
            // The combine's Q8_1 rows of xn (or of the residual it normed)
            // are stale now: the next mixer quantizes the changed rows.
            xn_input = {};
          }
        }
        return true;
      };
      if (!block.Lower(mix, feed))
        return false;
      if (detect)
        ScoreDetectors(il, base.res, 0, rows);
      // Every row of a batch (at most kBatchSessions * kDecodeRows) fits the
      // tap buffer; sessions find theirs at their batch offset.
      if (taps) {
        CaptureDFlashTaps(il, base.res, 0, rows);
      }
    }
    for (std::size_t i = 0; i < items.size(); ++i) {
      const auto n = static_cast<std::uint32_t>(items[i].tokens.size());
      s_ = RowScratch(base, offsets[i]);
      if (items[i].session->Cancelled() || !items[i].session->mtp_enabled_)
        continue;
      // No base keeps these rows: past here a failed wide pass cannot be
      // undone (UndoWidePass).
      if (wide)
        wide->hidden_written = true;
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
  bool ok = false;
  try {
    ok = body();
  } catch (...) {
    (void)hipStreamSynchronize(stream_);
    s_ = base;
    throw;
  }
  const auto status = hipStreamSynchronize(stream_);
  s_ = base;
  if (!ok || !Check(status, error)) {
    return false;
  }
  for (std::size_t i = 0; i < items.size(); ++i) {
    if (diagnostics_active_ && items[i].speculative)
      cycle_diagnostics_.verify_rows += items[i].tokens.size();
    if (items[i].session->Cancelled())
      continue;
    if (detect && Detects(*items[i].session))
      KeepDetectorScores(*items[i].session, offsets[i],
                         static_cast<std::uint32_t>(items[i].tokens.size()),
                         items[i].session->position_, false);
    items[i].session->position_ += items[i].tokens.size();
    if (sparse[i]) {
      items[i].session->blocks_ = complete[i];
    }
    if (items[i].session->kvarn_ && !FinishKvarn(*items[i].session, error))
      return false;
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
  return true;
}

bool Executor::SelectBatchLogits(std::uint32_t offset, std::uint32_t rows,
                                 float* logits, std::string* error) {
  if (rows == 0 || rows > std::max(options_.max_logit_rows, wide_rows_) ||
      offset > batch_rows_ || rows > batch_rows_ - offset) {
    return Fail(error, "logit rows outside the completed decode batch");
  }
  const std::size_t vocab = config().vocab_size;
  selected_logits_ = batch_logits_ + static_cast<std::size_t>(offset) * vocab;
  // The pinned staging buffer holds max_logit_rows rows; a wide
  // verification's rows download through it in pieces.
  for (std::uint32_t first = 0; logits != nullptr && first < rows;
       first += options_.max_logit_rows) {
    const std::size_t count =
        std::min(options_.max_logit_rows, rows - first) * vocab;
    if (!Check(hipMemcpyAsync(logits_host_, selected_logits_ + first * vocab,
                              count * sizeof(float), hipMemcpyDeviceToHost,
                              stream_),
               error) ||
        !Check(hipStreamSynchronize(stream_), error)) {
      return false;
    }
    std::copy_n(logits_host_, count, logits + first * vocab);
  }
  return true;
}

}  // namespace gufo::models::qwen4exp::rocm
