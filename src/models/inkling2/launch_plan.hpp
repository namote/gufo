#pragma once

#include "src/core/text/launch_plan.hpp"
#include "src/models/inkling2/decode_plan.hpp"
#include "src/models/inkling2/weights.hpp"

namespace gufo::models::inkling2 {

enum PrefillKey : unsigned {
  WideCtl = 1,
  PlainKv = 2,
  PlainOutput = 4,
  ExpertDelta = 8
};

// Each fragment uses the running ubatch's rows. The projection operand index
// is in shape.range, the repeated physical layer's history slot in
// Buffer.index.
inline core::plan::LaunchList PrefillVisitList(
    const Inkling2Weights& w, unsigned visit, const fast::LayerPlan& f,
    bool kvarn, bool input_terms, bool output_terms, unsigned key,
    std::size_t* expert_start = nullptr) {
  using namespace core::plan;
  const auto& c = w.config;
  const auto ip = c.PhysOfVisit(visit);
  const auto& l = w.layers[ip];
  const auto slot = c.VisitSlot(visit, ip);
  const bool loop = slot != ip, global = l.is_global;
  const bool three = global || loop;
  const Buffer x{"hidden"}, msg{"message"}, mixed{"mixed"}, in{"normed"},
      proj{"projections"}, planes{"planes", 0, Format::kBF16}, ob{"attention"},
      ao{"output"}, h{"expert_input"}, ids{"experts", 0, Format::kI32},
      groups{"groups"}, act{"activation"}, expert{"expert_output"},
      kv{"kv", slot, Format::kF16}, rec{"records", slot, Format::kBytes},
      hist{"conv_history", slot};
  LaunchList list{{x, msg, hist, kv, rec}, {x, hist, kv}, {}};
  auto add = [&](std::string_view name, std::vector<Buffer> reads,
                 std::vector<Buffer> writes, unsigned operand = 0,
                 Lane lane = Lane::kMain, bool join = false) {
    list.launches.emplace_back(Launch{name, Shape::PassRows(0, 0, operand),
                                      std::move(reads), std::move(writes), ip,
                                      lane, join});
  };
  const bool fused_input =
      loop && f.proj && (key & WideCtl) && !(key & PlainKv);
  if (l.attn_res_query)
    add(loop ? "MixStates" : "Mix", {x}, {loop ? mixed : in});
  if (loop)
    add(fused_input ? "CtlNorm" : "CtlPrefill",
        {msg, l.attn_res_query ? mixed : x}, {fused_input ? in : mixed});
  if ((!l.attn_res_query || loop) && !fused_input)
    for (unsigned j = 0; j < (three ? 3U : 1U); ++j)
      add("RmsNorm", {loop ? mixed : x}, {in}, j);
  const auto tiny = [&](Lane lane) {
    for (unsigned j = 0; j < (global ? 3U : 1U); ++j)
      add(f.tiny ? "SkinnyPrefill" : "TinyGemm", {in}, {{"tiny"}}, j, lane);
  };
  bool join = false;
  if (f.proj) {
    for (unsigned j : {2U, 3U, 4U})
      add("GemmDense", {in}, {{"side_proj"}}, j, Lane::kSide);
    if (f.tiny)
      tiny(Lane::kSide);
    for (unsigned j : {0U, 1U})
      add("GemmDense", {in}, {proj}, j);
    join = true;
  } else if (f.bproj) {
    for (unsigned j = 0; j < (three ? 3U : 1U); ++j)
      add("SplitBf16", {in}, {planes}, j);
    add("GemmBf16WmmaMulti", {planes}, {proj});
  } else {
    for (unsigned j : {0U, 2U, 3U, 4U, 1U})
      add("Gemm", {in}, {proj}, j);
  }
  if (input_terms) {
    add("InputTerms",
        f.proj ? std::vector<Buffer>{proj, {"side_proj"}, in}
               : std::vector<Buffer>{proj, in},
        {proj}, 0, Lane::kMain, join);
    join = false;
  }
  if (!f.proj || !f.tiny) {
    const auto before = list.launches.size();
    tiny(Lane::kMain);
    list.launches[before].join_before = join;
    join = false;
  }
  if (global && kvarn) {
    add("KvarnPack", {kv, rec}, {{"kv_workspace"}}, 0, Lane::kMain, join);
    join = false;
  }
  const Buffer cache = global && kvarn ? Buffer{"kv_workspace"} : kv;
  std::vector<Buffer> attention{proj, {"tiny"}, cache, hist};
  if (f.proj)
    attention.push_back({"side_proj"});
  add("AttnPrefill", std::move(attention), {ob, cache}, 0, Lane::kMain, join);
  if (global && kvarn) {
    add("KvarnQuantizeGroups", {cache}, {rec});
    add("KvarnStoreChunk", {cache}, {kv});
  }
  add("CaptureHistory", {proj, hist}, {hist}, 0);
  add("CaptureHistory", {proj, hist}, {hist}, 1);
  add("ConvStateUpdate", {proj, hist}, {hist}, 0);
  add("ConvStateUpdate", {proj, hist}, {hist}, 1);
  if (f.oproj && !(key & PlainOutput))
    add("OutputDense", {ob}, {ao});
  else if (f.boproj) {
    add("OutputPlanes", {ob}, {planes});
    add("OutputWmma", {planes}, {ao});
  } else
    add("OutputGemm", {ob}, {ao});
  if (output_terms)
    add("OutputTerms", {ob, ao}, {ao});
  add("CaptureHistory", {ao, hist}, {hist}, 2);
  if (ip % c.attn_res_block == 0) {
    add("Conv", {ao, hist}, {x}, 0);
    add("ConvStateUpdate", {ao, hist}, {hist}, 2);
    add("SaveBlock", {x}, {x});
  } else
    add("ConvAdd", {ao, hist, x}, {x, hist});
  add("CancelPoint", {}, {});
  add(loop ? "FfnMixStates" : "FfnMix", {x}, {loop ? mixed : h});
  if (loop) {
    const bool fused = f.moe >= 0 && (key & WideCtl);
    add(fused ? "FfnCtlNorm" : "FfnCtl", {mixed, msg}, {fused ? h : mixed});
    if (!fused)
      add("FfnRms", {mixed}, {h});
  }
  add("RouterPrefill", {h}, {{"router"}});
  add(c.n_expert_used == 8 && c.n_expert == 128 ? "TopkPrefill" : "RouterTopK",
      {{"router"}}, {ids});
  const bool split = key & ExpertDelta, fast = !split && (f.moe >= 0 || f.bmoe);
  if (f.bmoe && (c.n_expert_used != 8 || c.n_expert > 128))
    throw std::invalid_argument("inkling2: WMMA experts need 8 of <= 128");
  if (fast) {
    add("MoeRoute", {ids}, {groups});
    if (f.bmoe)
      add("ExpertPlanes", {h}, {planes});
  }
  if (expert_start)
    *expert_start = loop && ip + 1 < c.core_end ? list.launches.size()
                                                : std::dynamic_extent;
  if (split)
    add("AdaptedExperts", {ids, h}, {expert});
  else if (fast) {
    add(f.bmoe ? "MoeGuBf16Wmma" : "MoeGuPrefill",
        {groups, f.bmoe ? planes : h}, {act});
    add(f.bmoe ? "MoeDownBf16Wmma" : "MoeDownPrefill", {groups, act}, {expert});
  } else {
    add("RouteBuild", {ids}, {groups});
    add("MoeGate", {groups, h}, {act});
    add("Situ", {act}, {act});
    add("MoeDown", {groups, act}, {expert});
    add("MoeCombine", {expert, ids}, {expert});
  }
  add(fast ? "CapturePartials" : "CaptureHistory", {expert, hist}, {hist}, 3);
  if (fast)
    add("MoeTail", {expert, hist, x}, {x, hist});
  else {
    add("Conv", {expert, hist}, {ao}, 1);
    add("ConvStateUpdate", {expert, hist}, {hist}, 3);
    add("Add", {ao, x}, {x});
  }
  return list;
}

inline core::plan::LaunchList PrefillPassList(const Inkling2Config& c,
                                              bool draft,
                                              bool inverse = false) {
  using namespace core::plan;
  const Buffer tokens{"tokens", 0, Format::kI32}, x{"hidden"}, bank{"bank"},
      pre{"prelude"};
  LaunchList list{{tokens}, {x}, {}};
  auto add = [&](std::string_view name, Buffer in, Buffer out,
                 unsigned visit = 0) {
    list.launches.push_back({name, Shape::PassRows(), {in}, {out}, visit});
  };
  add("EmbedRows", tokens, x);
  add("EmbeddingNorm", x, x);
  add("InputRows", x, x);
  add("DenseItems", x, x);
  auto message = [&](std::string_view name, unsigned visit) {
    unsigned b = (c.PhysOfVisit(visit) - c.core_start) & 1;
    add(name, bank, {"message", b}, visit);
    auto& op = list.launches.back();
    op.lane = Lane::kSide;
    if (inverse)
      op.writes.push_back({"inverse_rms", b});
  };
  for (unsigned v = 0; v < c.n_visits; ++v) {
    const auto ip = c.PhysOfVisit(v);
    if (v == c.core_start)
      add("SavePrelude", x, pre);
    else if (ip == c.core_start && v != ip) {
      add("RestorePrelude", pre, bank, v);
      list.launches.back().reads.push_back(x);
      list.launches.back().writes.push_back(x);
      message("FirstMessage", v);
    }
    const auto slot = c.VisitSlot(v, ip);
    if (draft && DraftTap(slot) >= 0)
      add("DraftFeature", x, x, v);
    add("Layer", x, x, v);
    if (slot != ip) {
      auto& layer = list.launches.back();
      const unsigned b = (ip - c.core_start) & 1;
      layer.reads.push_back({"message", b});
      if (inverse)
        layer.reads.push_back({"inverse_rms", b});
      layer.join_before = true;
      if (ip + 1 < c.core_end) {
        message("NextMessage", v + 1);
        add("ExpertTail", x, x, v);
      }
    }
    add("VisitEnd", x, x, v);
  }
  return list;
}
inline core::plan::LaunchList AdaptedExpertList(bool bf16, bool gate_terms,
                                                bool down_terms) {
  using namespace core::plan;
  const Buffer ids{"experts", 0, Format::kI32}, x{"input"}, g{"groups"},
      gu{"gate_up"}, a{"activation"}, y{"expert_output"}, out{"combined"};
  LaunchList list{{x, ids}, {out}, {}};
  auto add = [&](std::string_view name, std::vector<Buffer> in, Buffer dst) {
    list.launches.push_back({name, Shape::PassRows(), std::move(in), {dst}});
  };
  add(bf16 ? "Group" : "Sort", {ids}, g);
  add(bf16 ? "BfGate" : "Gate", {g, x}, gu);
  if (gate_terms)
    add("GateTerms", {gu, x, ids}, gu);
  add("Situ", {gu}, a);
  add(bf16 ? "BfDown" : "Down", {g, a}, y);
  if (down_terms)
    add("DownTerms", {y, a, ids}, y);
  add("Combine", {ids, y}, out);
  return list;
}
enum RowOutputKey : unsigned {
  ArgmaxRows = 1,
  SampleRows = 2,
  CommitHistory = 4,
  InjectDraft = 8
};
inline core::plan::LaunchList RowOutputList(unsigned key) {
  using namespace core::plan;
  const Buffer logits{"logits"}, history{"history"}, features{"features"};
  LaunchList list{{logits, history, features}, {}, {}};
  auto op = [&](std::string_view name, Buffer src, Buffer dst) {
    list.launches.push_back({name, Shape::PassRows(), {src}, {dst}});
  };
  if (key & ArgmaxRows)
    op("Argmax", logits, {"argmax"});
  if (key & SampleRows)
    op("Sample", logits, {"token"});
  if (key & CommitHistory)
    op("CommitHistory", history, history);
  if (key & InjectDraft)
    op("DraftInject", features, {"draft_context"});
  return list;
}
inline core::plan::LaunchList PrefillHeadList(bool logits, bool draft,
                                              bool terms) {
  using namespace core::plan;
  const Buffer x{"hidden"}, norm{"normed"}, logits_out{"logits"},
      feat{"features"};
  LaunchList list{{logits ? norm : x}, {logits ? logits_out : norm}, {}};
  auto add = [&](std::string_view name, Buffer in, Buffer out) {
    list.launches.push_back({name, Shape::PassRows(), {in}, {out}});
  };
  if (logits) {
    add("HeadGemm", norm, logits_out);
    if (terms)
      add("HeadTerms", logits_out, logits_out);
    add("Softcap", logits_out, logits_out);
  } else {
    add("HeadMix", x, norm);
    add("HeadNorm", norm, norm);
    if (draft) {
      add("DraftCapture", norm, feat);
      add("DraftInject", feat, feat);
    }
  }
  return list;
}
}  // namespace gufo::models::inkling2
