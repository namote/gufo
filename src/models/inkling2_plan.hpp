#pragma once

#include "src/core/text/launch_plan.hpp"
#include "src/models/inkling2/engine.hpp"
#include "src/models/inkling2/hip/fast_plan.hpp"

namespace gufo::models::inkling2 {

// Stored BF16 dense weights with unadapted rows. Prefill is one
// final text ubatch with last-row logits and context equal to its end position.
// Decode and verify follow the arithmetic schedule with weight prefetch off.
inline std::vector<core::plan::BoundLaunch> PlanBf16Text(
    const Inkling2Config& c, const fast::DecodePlan& formats,
    const core::Capacities& capacity, core::plan::PassShape pass,
    const core::plan::KernelTable& kernels, KvType kv_type,
    bool half_controllers = true) {
  using namespace core::plan;
  ValidatePassShape(capacity, pass);
  const bool prefill = pass.kind == PassKind::kPrefill;
  const bool verify = pass.kind == PassKind::kVerify;
  const Inkling2Config
      geometry;  // The published kernels use this checkpoint layout.
  if ((verify &&
       pass.rows > (pass.sessions == 1 ? Engine::kMaxVerifyRows
                                       : Engine::kMaxBatchVerifyRows)) ||
      c.n_head != geometry.n_head || c.n_head_kv != geometry.n_head_kv ||
      c.head_dim != geometry.head_dim || c.n_embd != geometry.n_embd ||
      c.n_ff_expert != geometry.n_ff_expert ||
      c.n_expert_used != geometry.n_expert_used ||
      c.n_expert != geometry.n_expert || c.rel_dim != geometry.rel_dim ||
      c.conv_kernel != geometry.conv_kernel ||
      c.gate_rank != geometry.gate_rank || !formats.batch_capable ||
      !formats.head_bf16 || !c.n_passes || c.core_start >= c.core_end ||
      c.core_end > c.n_phys || c.n_phys != formats.layer.size() ||
      !c.attn_res_block ||
      c.n_visits != c.n_phys + uint64_t{c.n_passes - 1} * c.CoreLen() ||
      (prefill && (pass.sessions != 1 || pass.context < pass.rows)))
    throw std::invalid_argument("invalid BF16 text pass");
  const auto width = c.n_embd, attn = c.n_head * c.head_dim,
             kv_width = c.n_head_kv * c.head_dim, ff = c.n_ff_expert;
  const auto used = c.n_expert_used;
  if (!used || pass.rows > UINT32_MAX / used)
    throw std::invalid_argument("invalid expert row count");
  const auto pairs = pass.rows * used;
  const Buffer token{"token", 0, Format::kI32},
      pos{"position", 0, Format::kI32}, norm{"normed"}, mix{"mixed"},
      ctl{"controller"}, prelude{"prelude"}, projection{"projections"},
      ob{"attention"}, ao{"attention_output"}, expert{"expert_output"},
      ids{"expert_ids", 0, Format::kI32}, weights{"expert_weights"},
      groups{"groups", 0, Format::kI32}, partial{"expert_partials"},
      logits{"logits"};
  Buffer hidden{"hidden"}, msg{"messages"};
  LaunchList g{{token, pos}, {logits}, {}};
  uint32_t layer = 0, rows = pass.rows;
  const auto add = [&](std::string_view name, uint32_t cols, uint32_t inner,
                       std::vector<Buffer> reads,
                       std::vector<Buffer> writes) -> Launch& {
    return g.launches.emplace_back(Launch{
        name, {rows, cols, inner}, std::move(reads), std::move(writes), layer});
  };
  const auto weight = [&](std::string_view role, Format fmt = Format::kBytes) {
    Buffer b{role, layer, fmt};
    g.inputs.push_back(b);
    return b;
  };
  add("EmbedRows", width, 1, {token, weight("embedding")}, {hidden});
  add("RmsNorm", width, width, {hidden, weight("embedding_norm")}, {hidden});

  std::vector<Buffer> blocks, bank;
  size_t prelude_blocks = 0;
  struct Residual {
    Buffer history, write, weight, rows;
  };
  std::optional<Residual> pending;
  const auto flush = [&] {
    if (pending) {
      add("ConvResid", width, c.conv_kernel,
          {hidden, pending->rows, pending->history, pending->weight},
          {hidden, pending->write});
      pending.reset();
    }
  };
  const auto mix_residual = [&](Buffer dest, uint32_t queries,
                                std::string_view query,
                                bool states = false) -> Launch& {
    auto reads = blocks;
    reads.push_back(hidden);
    reads.push_back(weight(query));
    std::vector<Buffer> writes{dest};
    if (pending) {
      reads.insert(reads.end(),
                   {pending->rows, pending->history, pending->weight});
      writes.insert(writes.end(), {hidden, pending->write});
      pending.reset();
    }
    return add(states ? "MixStates" : "Mix", queries * width, width,
               std::move(reads), std::move(writes));
  };
  const auto message = [&](uint32_t target) {
    msg = {"messages", (target - c.core_start) % 2};
    auto& op = add("MixStates", kStreams * width, width, bank, {msg});
    const Buffer query{"message_query", target};
    g.inputs.push_back(query);
    op.reads.push_back(query);
    if (rows >= 1024)
      op.writes.push_back({"message_inverse_rms", msg.index});
    op.layer = target;
    op.lane = Lane::kSide;
  };
  for (uint32_t visit = 0; visit < c.n_visits; ++visit) {
    layer = c.PhysOfVisit(visit);
    const auto& format = formats.layer[layer];
    if (!format.bproj || !format.btiny || !format.boproj ||
        !(format.bmoe || format.moe == fast::kPlanMoeNvfp4 ||
          format.moe == fast::kPlanMoeQ8))
      throw std::invalid_argument("layer has no stored BF16 text route");
    const bool loop = c.IsCore(layer) && visit != layer;
    const bool global = c.global_layer[layer];
    const bool compressed = global && IsKvarn(kv_type);
    const uint32_t slot = loop ? c.n_phys + visit - c.core_end : layer;
    const Buffer kv{"kv", slot, Format::kF16}, kh{"k_history", slot},
        vh{"v_history", slot}, ah{"attention_history", slot},
        hist{"ffn_history", slot};
    const Buffer rec{"kv_records", slot, Format::kBytes};
    if (compressed) {
      g.inputs.push_back(rec);
      g.outputs.push_back(rec);
    }
    g.inputs.insert(g.inputs.end(), {kv, kh, vh, ah, hist});
    const Buffer kw = verify ? Buffer{"verify_k", slot} : kh,
                 vw = verify ? Buffer{"verify_v", slot} : vh,
                 aw = verify ? Buffer{"verify_attention", slot} : ah,
                 fw = verify ? Buffer{"verify_ffn", slot} : hist;
    g.outputs.insert(g.outputs.end(), {kv, kw, vw, aw, fw});
    if (layer == c.core_start) {
      flush();
      if (!loop) {
        add("Copy", width, 1, {hidden}, {prelude});
        prelude_blocks = blocks.size();
      } else {
        bank.assign(
            blocks.begin() + std::min(prelude_blocks + 1, blocks.size()),
            blocks.end());
        if (prefill) {
          bank.push_back(hidden);  // Ubatch swaps the end state into the bank.
          hidden = {"restored", visit};
        } else {
          const Buffer end{"bank_output"};
          add("Copy", width, 1, {hidden}, {end});
          bank.push_back(end);
        }
        add("Copy", width, 1, {prelude}, {hidden});
        blocks.resize(prelude_blocks);
        if (prefill)
          message(layer);
        else
          add("Mix", kStreams * c.CoreLen() * width, width, bank, {msg})
              .reads.push_back(weight("core_message_queries"));
      }
    }
    if (global)
      flush();
    const uint32_t inputs = global || loop ? 3 : 1;
    if (layer == 0)
      add(prefill ? "RmsNorm" : "Rms", width, width,
          {hidden, weight("attention_norm")}, {norm});
    else {
      auto& m = mix_residual(loop ? mix : norm, global ? 3 : 1,
                             "attention_mix_weights", prefill && loop);
      m.join_before = prefill && loop;
      if (m.join_before)
        m.writes.push_back({"mix_inverse_rms"});
      if (prefill && global && !loop)
        m.writes.insert(m.writes.end(), {{"normed", 1}, {"normed", 2}});
    }
    const Buffer h16{"expert_input", 0, Format::kF16};
    const auto control = [&](uint32_t n, bool expert_input = false) {
      const Buffer controller =
          weight(expert_input ? "ffn_controller" : "attention_controllers");
      if (prefill) {
        std::vector<Buffer> reads{msg, mix, controller, {"mix_inverse_rms"}};
        if (rows >= 1024)
          reads.push_back({"message_inverse_rms", msg.index});
        const bool narrow = expert_input && !format.bmoe;
        if (narrow && half_controllers && rows >= 512)
          add("CtlPrefill", n * c.gate_rank, width, reads, {norm, h16});
        else {
          std::vector<Buffer> streams;
          for (uint32_t j = 0; j < n; ++j)
            streams.push_back({"controller", j});
          add("CtlPrefill", n * c.gate_rank, width, reads, streams);
          for (uint32_t j = 0; j < n; ++j) {
            auto& rms = add("RmsNorm", width, width, {streams[j], controller},
                            {Buffer{"normed", j}});
            if (narrow)
              rms.writes.push_back(h16);
          }
        }
      } else {
        add("CtlGate", n * c.gate_rank, width, {msg, mix, controller}, {ctl});
        add("CtlApplyRms", n * width, c.gate_rank, {ctl, msg, mix, controller},
            {norm});
      }
    };
    if (loop)
      control(inputs);
    const uint32_t proj_width = 2 * (attn + kv_width) + c.n_head * c.rel_dim;
    const uint32_t tiny_width =
        c.n_head + (global ? 2 * c.n_head_kv * c.conv_kernel : 0);
    if (prefill) {
      std::vector<Buffer> planes;
      for (uint32_t j = 0; j < inputs; ++j) {
        planes.push_back({"projection_planes", j, Format::kBF16});
        add("SplitBf16", width, width, {Buffer{"normed", j}}, {planes.back()});
      }
      add("GemmBf16WmmaMulti", proj_width, width, planes, {projection})
          .reads.push_back(weight("attention_projections", Format::kBF16));
      const Buffer plane =
          compressed ? Buffer{"kv_workspace", 0, Format::kF16} : kv;
      std::vector<Buffer> prep{
          projection, plane, kh, vh, pos, weight("attention_parameters")};
      for (uint32_t j = 0; j < (global ? 3U : 1U); ++j) {
        Buffer skinny{"skinny", j};
        add("SkinnyPrefill", j ? c.n_head_kv * c.conv_kernel : c.n_head, width,
            {Buffer{"normed", j}, weight(j == 0   ? "sink_proj"
                                         : j == 1 ? "k_conv_proj"
                                                  : "v_conv_proj")},
            {skinny});
        prep.push_back(skinny);
      }
      if (compressed)
        add("KvarnPack", kv_width, pass.context - pass.rows, {kv, rec},
            {plane});
      add("AttnPrefill", attn, pass.context, std::move(prep), {ob, plane});
      if (compressed) {
        const auto end = KvarnRecordRows(pass.context);
        for (auto group = KvarnRecordRows(pass.context - pass.rows);
             group < end;) {
          const auto n =
              static_cast<uint32_t>(std::min<std::size_t>(64, end - group));
          auto& q = add("KvarnQuantizeGroups", kv_width, hip::kKvarnGroupTokens,
                        {plane}, {rec});
          q.shape.rows = n;
          q.shape.first_row = static_cast<uint32_t>(group + 1);
          group += n;
        }
        add("KvarnStoreChunk", kv_width, pass.context, {plane}, {kv});
      }
      add("ConvStateUpdate", kv_width, c.conv_kernel, {projection, kh}, {kh});
      add("ConvStateUpdate", kv_width, c.conv_kernel, {projection, vh}, {vh});
      const Buffer ap{"attention_planes", 0, Format::kBF16};
      add("SplitBf16", attn, attn, {ob}, {ap});
      add("GemmBf16Wmma", width, attn,
          {ap, weight("attention_output_weight", Format::kBF16)}, {ao});
    } else {
      add("GemvBf16", proj_width + tiny_width, width,
          {norm, weight("attention_projections", Format::kBF16)}, {projection});
      if (verify || compressed) {
        add("KvPrep", kv_width, c.conv_kernel,
            {projection, kh, vh, pos, weight("kv_conv")}, {kv, kw, vw});
        std::vector<Buffer> reads{projection, kv, pos,
                                  weight("attention_parameters")};
        if (compressed) {
          add("KvarnFlushRows", kv_width, pass.context, {kv, pos, rec}, {rec});
          reads.push_back(rec);
        }
        for (uint32_t first = 0; first < pass.rows;) {
          // BuildDecode reuses one eight-row attention workspace.
          rows = std::min(8U, pass.rows - first);
          auto& op = add(compressed ? "KvarnAttnDecode"
                                    : (global && pass.sessions == 1 && rows > 1
                                           ? "AttnDecodeRows"
                                           : "AttnDecode"),
                         attn, pass.context, reads, {ob});
          op.shape.first_row = first;
          first += rows;
        }
        rows = pass.rows;
      } else
        add("KvAttnDecode", attn, pass.context,
            {projection, kv, kh, vh, pos, weight("attention_parameters")},
            {ob, kv, kw, vw});
      add("GemvBf16", width, attn,
          {ob, weight("attention_output_weight", Format::kBF16)}, {ao});
    }
    if (prefill) {
      if (layer % c.attn_res_block == 0) {
        blocks.push_back(hidden);
        hidden = {"hidden", visit + 1};
        add("Conv", width, c.conv_kernel,
            {ao, ah, weight("attention_post_conv")}, {hidden});
        add("ConvStateUpdate", width, c.conv_kernel, {ao, ah}, {ah});
      } else
        add("ConvAdd", width, c.conv_kernel,
            {ao, ah, hidden, weight("attention_post_conv")}, {ah, hidden});
      auto& ffn_mix =
          mix_residual(loop ? mix : norm, 1, "ffn_mix_weights", loop);
      if (loop)
        ffn_mix.writes.push_back({"mix_inverse_rms"});
      if (!loop && !format.bmoe)
        ffn_mix.writes.push_back(h16);
    } else {
      auto reads = blocks;
      reads.insert(reads.end(), {hidden, ao, ah, weight("attention_post_conv"),
                                 weight("ffn_mix_weights")});
      std::vector<Buffer> writes{loop ? mix : norm, hidden, aw};
      if (layer % c.attn_res_block == 0) {
        blocks.push_back({"residual_block", visit});
        writes.push_back(blocks.back());
      }
      add("Mix", width, width, std::move(reads), std::move(writes));
    }
    if (loop)
      control(1, true);
    const Buffer activated{
        "activated", 0,
        prefill ? (format.bmoe ? Format::kBF16 : Format::kF16) : Format::kF32};
    if (prefill) {
      const Buffer router{"router"}, hplanes{"expert_planes", 0, Format::kBF16};
      add("RouterPrefill", c.n_expert, width, {norm, weight("router_weight")},
          {router});
      add("TopkPrefill", used, c.n_expert, {router, weight("router_bias")},
          {ids, weights});
      add("MoeRoute", used, c.n_expert, {ids, weights}, {groups});
      if (format.bmoe)
        add("SplitBf16", width, width, {norm}, {hplanes});
      if (loop && layer + 1 < c.core_end)
        message(layer + 1);
      add(format.bmoe ? "MoeGuBf16Wmma" : "MoeGuPrefill", ff, width,
          {format.bmoe ? hplanes : h16, groups, weight("expert_gate_up")},
          {activated})
          .shape.rows = pairs;
      add(format.bmoe ? "MoeDownBf16Wmma" : "MoeDownPrefill", width, ff,
          {activated, groups, weight("expert_down")}, {partial})
          .shape.rows = pairs;
      add("MoeTail", width, c.conv_kernel,
          {partial, hist, hidden, weight("ffn_post_conv")}, {hist, hidden});
    } else {
      add("Router", used, c.n_expert, {norm, weight("router_weight")},
          {ids, weights});
      if (format.bmoe) {
        const Buffer gu{"gate_up"};
        add("MoeRouteGroup", used, c.n_expert, {ids}, {groups});
        add("MoeGemvBf16", 2 * ff, width,
            {norm, groups, weight("expert_gate_up")}, {gu})
            .shape.rows = pairs;
        add("Situ", ff, 2 * ff, {gu}, {activated}).shape.rows = pairs;
        add("MoeGemvBf16", width, ff,
            {activated, groups, weight("expert_down")}, {partial})
            .shape.rows = pairs;
        add("MoeCombine", width, used, {partial, weights}, {expert});
      } else if (rows >= 8 ||
                 (verify && rows >= (pass.sessions == 1 ? 4U : 6U))) {
        const Buffer quant{"quantized_experts", 0, Format::kQ8};
        add("MoeRouteGroup", used, c.n_expert, {ids}, {groups});
        add("MoeQuantGrouped", width, width, {norm, groups}, {quant});
        add("MoeGuGrouped", ff, width,
            {quant, groups, weight("expert_gate_up")}, {activated})
            .shape.rows = pairs;
        add("MoeQuantGrouped", ff, ff, {activated, groups}, {quant})
            .shape.rows = pairs;
        add("MoeDownGrouped", width, ff,
            {quant, groups, weights, weight("expert_down")}, {partial})
            .shape.rows = pairs;
      } else if (format.moe == fast::kPlanMoeNvfp4) {
        add("MoeGuDown", width, ff,
            {norm, ids, weights, weight("expert_gate_up"),
             weight("expert_down")},
            {partial});
      } else {
        add("MoeGu", ff, width, {norm, ids, weight("expert_gate_up")},
            {activated})
            .shape.rows = pairs;
        add("MoeDownE", width, ff,
            {activated, ids, weights, weight("expert_down")}, {partial})
            .shape.rows = pairs;
      }
      pending = Residual{hist, fw, weight("ffn_post_conv"),
                         format.bmoe ? expert : partial};
    }
  }
  layer = c.n_phys;
  if (prefill)
    rows = 1;
  mix_residual(mix, 1, "output_mix_weights", prefill).shape.first_row =
      prefill ? pass.rows - 1 : 0;
  add("RmsNorm", width, width, {mix, weight("output_norm")}, {norm});
  add("GemvBf16", c.n_vocab_text, width,
      {norm, weight("output_head", Format::kBF16)}, {logits});
  if (prefill)
    add("Softcap", c.n_vocab_text, 1, {logits}, {logits});
  return BuildPlan(std::move(g), capacity, pass, kernels);
}
}  // namespace gufo::models::inkling2
