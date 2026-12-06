#pragma once

#include "src/core/text/launch_plan.hpp"
#include "src/models/qwen/adaptation.hpp"
#include "src/models/qwen/hip/detail/attention_policy.hpp"
#include "src/models/qwen/hip/kvarn_layout.hpp"

namespace gufo::models::qwen {

// Single-session, unrotated text pass with BF16 projection matrices. Each
// entry names a kernel-family launcher. The prefill head reads the last row;
// the verification head reads every row. KVarN prepares the incoming tail
// with the same group plan as the arena. workspace_rows is GetMaxBatch().
inline std::vector<core::plan::BoundLaunch> PlanBf16TextPass(
    const ModelConfig& c, const hip::QwenExecutionPolicy& policy,
    const core::Capacities& capacity, core::plan::PassShape pass,
    const core::plan::KernelTable& kernels, std::uint32_t workspace_rows,
    hip::KvarnTail tail, bool logits = true) {
  using namespace core::plan;
  ValidatePassShape(capacity, pass);
  const bool decode = pass.kind == PassKind::kDecode;
  const bool prefill = pass.kind == PassKind::kPrefill;
  const bool kvarn = policy.UsesKvarnAttentionKv();
  const auto h = c.hidden_size, a = c.AttentionSize();
  const auto kv_width = c.num_key_value_heads * c.head_dim;
  if (!c.IsValidQwen() ||
      !hip::QwenExecutionPolicyUnsupportedReason(policy).empty() ||
      pass.sessions != 1 || pass.rows > workspace_rows ||
      pass.context < pass.rows || pass.context > c.context_length ||
      (!logits && pass.kind == PassKind::kVerify))
    throw std::invalid_argument("invalid single-session text pass");
  const bool fused =
      hip::ResolveQwenLayerRoute(policy,
                                 prefill ? hip::QwenExecutionMode::kPrefill
                                         : hip::QwenExecutionMode::kDecode,
                                 true)
          .fuse_qk_norm_rope_kv &&
      hip::detail::IsFusedQkNormSupported(c.head_dim);
  const hip::detail::AttentionSupportParams attention{
      pass.rows,
      pass.context - pass.rows,
      capacity.context,
      c.num_attention_heads,
      c.num_key_value_heads,
      c.head_dim,
      policy.UsesFp16AttentionKv(),
      policy.UsesFp16AttentionKv()};
  if ((!decode && !fused) ||
      (prefill && !kvarn &&
       !hip::detail::IsTiledAttentionSupported(attention)) ||
      (kvarn && pass.kind == PassKind::kVerify &&
       pass.rows > hip::kKvarnMaxPassRows) ||
      (kvarn && (c.num_attention_heads != hip::kKvarnQueryHeads ||
                 c.num_key_value_heads != hip::kKvarnKvHeads ||
                 !hip::KvarnSupportsHeadDim(c.head_dim))))
    throw std::invalid_argument("unsupported attention layout for text plan");

  const Buffer tokens{"tokens", 0, Format::kI32},
      pos{"position", 0, Format::kI32};
  const Buffer hidden{"hidden"}, norm{"norm"},
      half{"staging", 0, Format::kBF16}, quantized{"quantized", 0, Format::kQ8},
      qkv{"qkv"}, q{"query"}, k{"key"}, v{"value"}, gate{"gate"},
      alpha{"alpha"}, beta{"beta"}, mix{"context"}, act{"activation"}, up{"up"},
      out{"projected"}, scores{"logits"};
  LaunchList list{{tokens, pos}, {}, {}};
  const auto workspace_bytes =
      std::size_t{workspace_rows} * c.intermediate_size * sizeof(float);
  const bool kvarn_prefill =
      kvarn && prefill &&
      !hip::UseKvarnPrefillPass(
          pass.rows, hip::KvarnPrefillHeadsPerGroup(
                         pass.context, workspace_bytes, workspace_bytes));
  bool writes_records = false;
  if (kvarn) {
    const auto prepare = [&](const auto& cache_plan) {
      if (!cache_plan.error.empty())
        throw std::invalid_argument(std::string(cache_plan.error));
      if (!cache_plan.groups)
        return;
      Launch flush{"KvarnFlush",
                   {cache_plan.groups, kv_width, c.FullAttentionLayerCount(),
                    cache_plan.first_group},
                   {},
                   {}};
      for (unsigned i = 0; i < c.FullAttentionLayerCount(); ++i) {
        flush.reads.push_back({"kv", i, Format::kF16});
        flush.writes.push_back({"kv_records", i, Format::kBytes});
      }
      list.launches.push_back(std::move(flush));
    };
    const auto start = pass.context - pass.rows;
    if (kvarn_prefill) {
      const auto plan = hip::PlanKvarnPrefill(tail, start, pass.rows);
      prepare(plan);
      writes_records = plan.flushed_end > plan.target;
    } else {
      const auto plan = hip::PlanKvarnPass(tail, start, pass.rows);
      prepare(plan);
      writes_records = plan.boundary != 0;
    }
  }
  std::uint32_t rows = pass.rows, layer = 0;
  const auto add = [&](std::string_view name, std::uint32_t cols,
                       std::uint32_t inner, std::vector<Buffer> reads,
                       std::vector<Buffer> writes) {
    list.launches.push_back({name,
                             {rows, cols, inner},
                             std::move(reads),
                             std::move(writes),
                             layer});
  };
  const auto weight = [&](std::string_view name,
                          Format format = Format::kBF16) {
    Buffer w{name, layer, format};
    list.inputs.push_back(w);
    return w;
  };
  const auto project = [&](std::string_view name, Buffer x, Buffer y,
                           std::uint32_t cols, std::uint32_t inner) {
    add(decode ? "GEMV" : "ExactBf16GEMMFp32SmallBatch", cols, inner,
        {weight(name), x}, {y});
  };
  const auto rms = [&](std::string_view name) {
    add(decode ? "RMSNorm" : "BatchedRMSNorm", h, h,
        {weight(name, Format::kF32), hidden},
        prefill ? std::vector<Buffer>{norm, half} : std::vector<Buffer>{norm});
  };
  const auto residual = [&] {
    add(decode ? "ResidualAdd" : "BatchedResidualAdd", h, 1, {hidden, out},
        {hidden});
  };
  const auto quantize = [&](std::uint32_t width) {
    add("QuantizeActivationQ8_1", width, width, {half}, {quantized});
  };
  add(decode ? "EmbeddingLookup" : "BatchedEmbeddingLookup", h, 1,
      {weight("embedding"), tokens}, {hidden});
  for (; layer < c.num_layers; ++layer) {
    rms("attn_norm");
    const bool attention_layer = IsFullAttentionLayer(c, layer);
    if (attention_layer) {
      const Buffer cache{"kv", layer / c.full_attention_interval,
                         (kvarn || policy.UsesFp16AttentionKv())
                             ? Format::kF16
                             : Format::kF32};
      list.inputs.push_back(cache);
      list.outputs.push_back(cache);
      if (decode)
        add("FusedQKVProjections", 2 * (a + kv_width), h,
            {weight("q_weight"), weight("k_weight"), weight("v_weight"), norm},
            {qkv, k, v});
      else {
        project("q_weight", norm, qkv, 2 * a, h);
        project("k_weight", norm, k, kv_width, h);
        project("v_weight", norm, v, kv_width, h);
      }
      add(decode ? "UnpackQG" : "BatchedUnpackQG", a, 2 * a, {qkv}, {q, gate});
      const Buffer qgamma = weight("q_norm", Format::kF32),
                   kgamma = weight("k_norm", Format::kF32);
      if (fused) {
        add(decode ? "FusedQKNormRoPEKvWrite" : "BatchedFusedQKNormRoPEKvWrite",
            a, c.head_dim, {q, k, v, qgamma, kgamma, pos},
            kvarn ? std::vector<Buffer>{q, k}
                  : std::vector<Buffer>{q, k, cache});
      } else {
        add("PerHeadRMSNorm", a, c.head_dim, {q, qgamma}, {q});
        add("PerHeadRMSNorm", kv_width, c.head_dim, {k, kgamma}, {k});
        add("RoPE", a, c.rotary_dim, {q, k, pos}, {q, k});
      }
      if (kvarn) {
        const Buffer records{"kv_records", cache.index, Format::kBytes};
        list.inputs.push_back(records);
        if (decode) {
          add("KvarnWriteRows", kv_width, 1, {k, v, pos}, {cache});
          add("KvarnDecodeAttention", a, pass.context,
              {q, gate, cache, records, pos}, {mix});
        } else {
          add(kvarn_prefill ? "KvarnPrefillAttention" : "KvarnPassAttention", a,
              pass.context, {q, k, v, gate, cache, records, pos},
              writes_records ? std::vector<Buffer>{mix, cache, records}
                             : std::vector<Buffer>{mix, cache});
          list.outputs.push_back(records);
        }
      } else {
        if (!fused)
          add("WriteKVCache", kv_width, 1, {k, v, pos}, {cache});
        if (decode && hip::detail::IsSplitKDecodeAttentionSupported(
                          pass.context, c.num_attention_heads,
                          c.num_key_value_heads, c.head_dim)) {
          // Create allocates DecodeAttentionScratchElements for every arena.
          const Buffer partials{"attention_partials"};
          add("SplitKAttentionPartials", a, pass.context, {q, cache, pos},
              {partials});
          add("SplitKAttentionReduce", a,
              hip::detail::SelectDecodeAttentionSplitCount(pass.context),
              {partials, gate}, {mix});
        } else {
          add(decode    ? "Attention"
              : prefill ? "QwenWmmaAttention"
                        : "CausalDecodeAttention",
              a, pass.context, {q, gate, cache, pos}, {mix});
        }
      }
    } else {
      const auto index = c.SsmLayerIndex(layer);
      const Buffer hist{"history", index},
          state{"state", index,
                policy.UsesBf16RecurrentState()   ? Format::kBF16
                : policy.UsesFp16RecurrentState() ? Format::kF16
                                                  : Format::kF32};
      list.inputs.insert(list.inputs.end(), {hist, state});
      list.outputs.insert(list.outputs.end(), {hist, state});
      if (decode)
        add("FusedSSMInputProjections",
            c.SsmQkvSize() + c.ssm_inner_size + 2 * c.ssm_time_step_rank, h,
            {weight("qkv_weight"), weight("gate_weight"),
             weight("alpha_weight"), weight("beta_weight"), norm},
            {qkv, gate, alpha, beta});
      else {
        if (prefill)
          quantize(h);
        project("qkv_weight", norm, qkv, c.SsmQkvSize(), h);
        project("gate_weight", norm, gate, c.ssm_inner_size, h);
        project("alpha_weight", norm, alpha, c.ssm_time_step_rank, h);
        project("beta_weight", norm, beta, c.ssm_time_step_rank, h);
      }
      add(decode    ? "SSMConvRecurrence"
          : prefill ? "BatchedSSMConvRecurrenceRowSplit"
                    : "SSMConvRecurrenceBatch",
          c.ssm_inner_size, c.ssm_state_size,
          {qkv, gate, alpha, beta, hist, state, weight("conv1d", Format::kF32),
           weight("ssm_a", Format::kF32), weight("ssm_dt", Format::kF32),
           weight("ssm_norm", Format::kF32)},
          {state, hist, mix});
    }
    const auto cols = attention_layer ? a : c.ssm_inner_size;
    if (prefill) {
      add("FloatToBfloat16", cols, cols, {mix}, {half});
      quantize(cols);
    }
    project(attention_layer ? "attention_out" : "ssm_out", mix, out, h, cols);
    residual();
    rms("ffn_norm");
    if (decode)
      add("FusedSwiGLUGEMV", c.intermediate_size, h,
          {weight("ffn_gate"), weight("ffn_up"), norm}, {act});
    else {
      if (prefill)
        quantize(h);
      project("ffn_gate", norm, gate, c.intermediate_size, h);
      project("ffn_up", norm, up, c.intermediate_size, h);
      add("BatchedSwiGLUActivation", c.intermediate_size, c.intermediate_size,
          {gate, up},
          prefill ? std::vector<Buffer>{act, half} : std::vector<Buffer>{act});
      if (prefill)
        quantize(c.intermediate_size);
    }
    project("ffn_down", act, out, h, c.intermediate_size);
    residual();
  }
  if (logits) {
    if (prefill)
      rows = 1;
    add(pass.kind == PassKind::kVerify ? "BatchedRMSNorm" : "RMSNorm", h, h,
        {weight("head_norm", Format::kF32), hidden}, {norm});
    if (prefill)
      list.launches.back().shape.first_row = pass.rows - 1;
    add(pass.kind == PassKind::kVerify ? "ExactBf16GEMMFp32SmallBatch" : "GEMV",
        c.vocab_size, h, {weight("head"), norm}, {scores});
    const Buffer sampled{"argmax", 0, Format::kI32};
    add(prefill ? "GPUArgmax" : "BatchedGPUArgmax", 1, c.GenerationVocabSize(),
        {scores}, {sampled});
    list.outputs.insert(list.outputs.end(), {scores, sampled});
  } else
    list.outputs.push_back(hidden);
  return BuildPlan(std::move(list), capacity, pass, kernels);
}
}  // namespace gufo::models::qwen
