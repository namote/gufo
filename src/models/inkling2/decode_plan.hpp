#pragma once

#include "src/core/text/launch_plan.hpp"
#include "src/models/inkling2/config.hpp"
#include "src/models/inkling2/hip/fast_plan.hpp"

namespace gufo::models::inkling2 {

inline constexpr unsigned kDecodeTile = 8;
struct DecodeShape {
  enum Flag : unsigned {
    FullTile = 1,
    BeyondTile = 2,
    GroupExperts = 4,
    Verify = 8,
    SharedKv = 16,
    Prefetch = 32,
    Deep = 64
  };
  unsigned bits;
  auto operator<=>(const DecodeShape&) const = default;
  bool has(Flag f) const { return (bits & f) != 0; }
  // Ignore distinctions the resident families cannot observe, including the
  // plain-row expert/head fragments of an adapted pass.
  static unsigned Mask(const Inkling2Config& c, const fast::DecodePlan& f,
                       bool kvarn) {
    unsigned mask =
        Verify | (kvarn ? 0U : SharedKv) | (f.head_fast ? FullTile : 0U);
    for (unsigned i = 0; i < c.n_phys; ++i) {
      const auto& p = f.layer[i];
      if (p.proj)
        mask |= FullTile;
      if (p.proj || p.oproj)
        mask |= BeyondTile;
      if (p.moe >= 0)
        mask |= GroupExperts;
      if (p.proj || p.bproj || p.oproj || p.boproj)
        mask |= Prefetch;
      if (c.global_layer[i] && (p.oproj || p.boproj))
        mask |= Deep;
    }
    return mask;
  }
  static DecodeShape Of(unsigned rows, bool verify, bool single, bool prefetch,
                        int context, unsigned mask) {
    const bool grouped =
        rows >= kDecodeTile || (verify && rows >= (single ? 4U : 6U));
    return {mask &
            ((rows >= kDecodeTile ? FullTile : 0U) |
             (rows > kDecodeTile ? BeyondTile : 0U) |
             (grouped ? GroupExperts : 0U) | (verify ? Verify : 0U) |
             (verify && single ? SharedKv : 0U) | (prefetch ? Prefetch : 0U) |
             (prefetch && context >= 8192 ? Deep : 0U))};
  }
};
enum class TileRange { kAll, kShared, kTail };
template<TileRange Range = TileRange::kAll, class Fn>
void DecodeTiles(int rows, Fn launch) {
  const bool tail = rows % kDecodeTile == 1;
  const int first = Range == TileRange::kTail ? rows - int(tail) : 0;
  const int end = Range == TileRange::kShared ? rows - int(tail) : rows;
  for (int i = first; i < end; i += kDecodeTile)
    launch(std::size_t(i), std::min(int(kDecodeTile), end - i));
}
enum PrefetchWeight : unsigned { ProjectionWeight, OutputWeight, NextWeight };
struct DecodeSites {
  bool query_mix{}, inputs{}, output{}, experts{};
};
inline int DraftTap(unsigned slot) {
  return slot == 5 ? 0 : slot == 29 ? 1 : slot == 47 ? 2 : -1;
}

template<class Add>
void DecodeExperts(const fast::LayerPlan& f, DecodeShape key, Add add) {
  using core::plan::Buffer;
  const Buffer h{"expert_input"},
      ids{"expert_ids", 0, core::plan::Format::kI32},
      groups{"groups", 0, core::plan::Format::kI32},
      quant{"quantized", 0, core::plan::Format::kQ8}, act{"activation"},
      expert{"expert_output"};
  auto op = [&](auto name, std::vector<Buffer> in, std::vector<Buffer> out) {
    add(name, std::move(in), std::move(out));
  };
  if (f.moe >= 0) {
    if (key.has(DecodeShape::GroupExperts)) {
      op("RouteGroup", {ids}, {groups});
      op("QuantExpertInput", {h}, {quant});
      op("GroupedGate", {quant, groups}, {act});
      op("QuantExpertActivation", {act}, {quant});
      op("GroupedDown", {quant, groups, ids}, {expert});
    } else if (f.moe == fast::kPlanMoeNvfp4)
      op("FusedExperts", {h, ids}, {expert});
    else {
      op("ExpertGate", {h, ids}, {act});
      op("ExpertDown", {act, ids}, {expert});
    }
  } else {
    op(f.bmoe ? "RouteGroup" : "RouteBuild", {ids}, {groups});
    op(f.bmoe ? "Bf16ExpertGate" : "GenericExpertGate", {h, groups}, {act});
    op("ExpertSitu", {act}, {act});
    op(f.bmoe ? "Bf16ExpertDown" : "GenericExpertDown", {act, groups},
       {expert});
    op("CombineExperts", {expert, ids}, {expert});
  }
}
template<class Add>
void DecodeHead(const fast::DecodePlan& format, DecodeShape key, Add add) {
  using core::plan::Buffer;
  const Buffer norm{"head_norm"}, logits{"logits"},
      quant{"quantized", 0, core::plan::Format::kQ8};
  auto op = [&](auto name, Buffer in, Buffer out) {
    add(name, std::vector<Buffer>{in}, std::vector<Buffer>{out});
  };
  if (format.head_fast) {
    if (key.has(DecodeShape::FullTile)) {
      op("QuantHead", norm, quant);
      op("HeadMma", quant, logits);
    } else
      op("HeadQ8", norm, logits);
  } else if (format.head_bf16)
    op("HeadBf16", norm, logits);
  else {
    op("HeadGemm", norm, logits);
    op("HeadSoftcap", logits, logits);
  }
}

// A bound launch carries the physical weight layer, the visit's KV slot
// (shape.range), and the operand ordinal where a family takes one tensor.
inline core::plan::LaunchList DecodeLaunchList(
    const Inkling2Config& c, const fast::DecodePlan& f,
    std::span<const DecodeSites> sites, DecodeShape key, bool kvarn, bool draft,
    bool head_terms) {
  using namespace core::plan;
  const Buffer step{"step", 0, Format::kI32},
      weights{"weights", 0, Format::kBytes}, x{"hidden"}, prelude{"prelude"},
      bank{"bank"}, msg{"messages"}, mixed{"mixed"}, ctl{"controller"},
      in{"normalized"}, proj{"projections"}, tiny{"sink_taps"},
      quant{"quantized", 0, Format::kQ8}, ob{"attention"}, out{"output"},
      h{"expert_input"}, ids{"expert_ids", 0, Format::kI32},
      expert{"expert_output"}, norm{"head_norm"}, logits{"logits"};
  LaunchList list{{step, weights}, {logits}, {}};
  unsigned layer = 0, slot = 0;
  auto add = [&](std::string_view name, std::vector<Buffer> reads,
                 std::vector<Buffer> writes, unsigned operand = 0) -> Launch& {
    return list.launches.emplace_back(
        Launch{name, Shape::PassRows(operand, 0, slot), std::move(reads),
               std::move(writes), layer});
  };
  bool side = false;
  auto touch = [&](std::string_view name, PrefetchWeight offset) {
    side = true;
    add(name, {weights}, {}, offset).lane = Lane::kSide;
  };
  auto history = [&](Launch& op, unsigned index, std::string_view live,
                     std::string_view saved) {
    Buffer b{live, index};
    list.inputs.push_back(b);
    op.reads.push_back(b);
    const Buffer dest = key.has(DecodeShape::Verify) ? Buffer{saved, index} : b;
    op.writes.push_back(dest);
    list.outputs.push_back(dest);
  };
  std::optional<unsigned> pending;
  auto finish = [&](Launch& op) {
    if (pending) {
      op.reads.push_back(expert);
      history(op, *pending, "ffn_history", "verify_ffn");
      op.writes.push_back(x);
      pending.reset();
    }
  };
  add("Embed", {step}, {x});
  add("EmbedNorm", {x}, {x});
  for (unsigned visit = 0; visit < c.n_visits; ++visit) {
    layer = c.PhysOfVisit(visit);
    slot = c.VisitSlot(visit, layer);
    const bool loop = slot != layer, global = c.global_layer[layer];
    const auto& p = f.layer[layer];
    const auto& s = sites[layer];
    const bool compressed = kvarn && global;
    if (layer == c.core_start) {
      if (pending)
        finish(add("Flush", {x}, {}));
      if (!loop)
        add("SavePrelude", {x}, {prelude});
      else {
        add("SaveBank", {x}, {bank});
        add("RestorePrelude", {prelude}, {x});
        add("Messages", {bank}, {msg});
      }
    }
    if (key.has(DecodeShape::Prefetch) && (p.proj || p.bproj)) {
      touch("TouchProjection", ProjectionWeight);
    }
    if (pending && (global || !s.query_mix))
      finish(add("Flush", {x}, {}));
    if (s.query_mix)
      finish(add("MixAttention", {x}, {loop ? mixed : in}));
    if (draft && DraftTap(slot) >= 0)
      add("CaptureVisit", {x}, {{"features", unsigned(DraftTap(slot))}});
    if (loop)
      add("ControllerAttention", {s.query_mix ? mixed : x, msg}, {ctl});
    if (loop || !s.query_mix)
      add(loop ? "ControllerAttentionNorm" : "AttentionNorm", {loop ? ctl : x},
          {in});
    const bool fused_tiny = p.tiny && (p.proj || p.btiny);
    std::vector<Buffer> projections{proj};
    if (fused_tiny)
      projections.push_back(tiny);
    if (p.proj) {
      if (key.has(global || loop ? DecodeShape::FullTile
                                 : DecodeShape::BeyondTile)) {
        add("QuantInputs", {in}, {quant});
        add("ProjectMma", {in, quant}, projections);
      } else
        add("ProjectQ8", {in}, projections);
    } else if (p.bproj)
      add("ProjectBf16", {in}, projections);
    else
      for (unsigned i = 0; i < 5; ++i)
        add("ProjectMatrix", {in}, {proj}, i);
    if (s.inputs)
      add("InputTerms", {in, proj}, {proj});
    if (!fused_tiny) {
      if (p.tiny)
        add("Tiny", {in}, {tiny});
      else
        for (unsigned i = 0; i < (global ? 3U : 1U); ++i)
          add("TinyMatrix", {in}, {tiny}, i);
    }
    if (key.has(DecodeShape::Prefetch) && (p.oproj || p.boproj) &&
        (!global || !key.has(DecodeShape::Deep))) {
      touch("TouchOutput", OutputWeight);
    }
    const Buffer kv{"kv", slot, Format::kF16};
    list.inputs.push_back(kv);
    list.outputs.push_back(kv);
    auto& prep = add(key.has(DecodeShape::Verify) || compressed ? "PrepareKv"
                                                                : "KvAttention",
                     {proj, tiny, kv}, {kv});
    history(prep, slot, "k_history", "verify_k");
    history(prep, slot, "v_history", "verify_v");
    if (compressed) {
      const Buffer records{"records", slot, Format::kBytes};
      list.inputs.push_back(records);
      list.outputs.push_back(records);
      add("FlushKv", {kv, records}, {kv, records});
      add("KvarnAttention", {kv, records, proj, tiny}, {ob});
    } else if (key.has(DecodeShape::SharedKv) && global) {
      add("VerifyAttentionRows", {kv, proj, tiny}, {ob});
      add("VerifyAttentionTail", {kv, proj, tiny}, {ob});
    } else if (key.has(DecodeShape::Verify))
      add("VerifyAttention", {kv, proj, tiny}, {ob});
    else
      prep.writes.push_back(ob);
    if (p.oproj && key.has(DecodeShape::BeyondTile)) {
      add("QuantOutput", {ob}, {quant});
      add("OutputMma", {quant}, {out});
    } else
      add(p.oproj    ? "OutputQ8"
          : p.boproj ? "OutputBf16"
                     : "OutputMatrix",
          {ob}, {out});
    if (s.output)
      add("OutputTerms", {ob, out}, {out});
    if (key.has(DecodeShape::Prefetch) && visit + 1 < c.n_visits) {
      const auto& next = f.layer[c.PhysOfVisit(visit + 1)];
      if (next.proj || next.bproj) {
        touch("TouchNext", NextWeight);
      }
    }
    history(add("MixFfn", {x, out}, {x, loop ? mixed : h}), slot,
            "attention_history", "verify_attention");
    if (loop) {
      add("ControllerFfn", {mixed, msg}, {ctl});
      add("ControllerFfnNorm", {ctl}, {h});
    }
    add("Router", {h}, {ids});
    if (s.experts)
      add("ExpertRuns", {h, ids}, {expert});
    else
      DecodeExperts(p, key, add);
    add("SaveResidual", {expert}, {});
    pending = slot;
  }
  layer = c.n_phys;
  slot = 0;
  finish(add("OutputMix", {x}, {mixed}));
  add("OutputNorm", {mixed}, {norm});
  if (draft)
    add("CaptureOutput", {norm}, {{"features", 3}});
  const auto begin = list.launches.size();
  if (head_terms)
    add("HeadRuns", {norm}, {logits});
  else
    DecodeHead(f, key, add);
  list.launches[begin].join_before = side;
  return list;
}
}  // namespace gufo::models::inkling2
