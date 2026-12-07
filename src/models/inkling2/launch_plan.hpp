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
  const auto block = c.Decoder().At(visit);
  const auto [ip, slot] = block.position;
  const auto& l = w.layers[ip];
  const bool loop = block.position.repeated(), global = block.global_attention;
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
    list.Add(name, std::move(reads), std::move(writes), ip,
             Shape::PassRows(0, 0, operand), lane, join);
  };
  const families::decoder::RowLaunch op{ip};
  const auto mix = [&](families::decoder::Mixer) {
    const bool fused_input =
        loop && f.proj && (key & WideCtl) && !(key & PlainKv);
    families::decoder::Normalized(
        [&] {
          if (l.attn_res_query)
            add(loop ? "MixStates" : "Mix", {x}, {loop ? mixed : in});
          if (loop)
            add(fused_input ? "CtlNorm" : "CtlPrefill",
                {msg, l.attn_res_query ? mixed : x},
                {fused_input ? in : mixed});
          if ((!l.attn_res_query || loop) && !fused_input)
            for (unsigned j = 0; j < (three ? 3U : 1U); ++j)
              add("RmsNorm", {loop ? mixed : x}, {in}, j);
        },
        [&] {
          const auto tiny = [&](Lane lane) {
            for (unsigned j = 0; j < (global ? 3U : 1U); ++j)
              add(f.tiny ? "SkinnyPrefill" : "TinyGemm", {in}, {{"tiny"}}, j,
                  lane);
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
            add("KvarnPack", {kv, rec}, {{"kv_workspace"}}, 0, Lane::kMain,
                join);
            join = false;
          }
          const Buffer cache = global && kvarn ? Buffer{"kv_workspace"} : kv;
          std::vector<Buffer> attention{proj, {"tiny"}, cache, hist};
          if (f.proj)
            attention.push_back({"side_proj"});
          add("AttnPrefill", std::move(attention), {ob, cache}, 0, Lane::kMain,
              join);
          if (global && kvarn) {
            add("KvarnQuantizeGroups", {cache}, {rec});
            add("KvarnStoreChunk", {cache}, {kv});
          }
          add("CaptureHistory", {proj, hist}, {hist}, 0);
          add("CaptureHistory", {proj, hist}, {hist}, 1);
          add("ConvStateUpdate", {proj, hist}, {hist}, 0);
          add("ConvStateUpdate", {proj, hist}, {hist}, 1);
          const bool direct = f.oproj && !(key & PlainOutput),
                     planes_output = !direct && f.boproj;
          families::decoder::AppendProjection(
              list,
              op(direct          ? "OutputDense"
                 : planes_output ? "OutputWmma"
                                 : "OutputGemm",
                 {planes_output ? planes : ob}, {ao}),
              op(output_terms ? "OutputTerms" : "", {ob, ao}, {ao}),
              op(planes_output ? "OutputPlanes" : "", {ob}, {planes}));
        },
        [&] {
          add("CaptureHistory", {ao, hist}, {hist}, 2);
          if (block.starts_residual_group) {
            add("Conv", {ao, hist}, {x}, 0);
            add("ConvStateUpdate", {ao, hist}, {hist}, 2);
            add("SaveBlock", {x}, {x});
          } else
            add("ConvAdd", {ao, hist, x}, {x, hist});
          add("CancelPoint", {}, {});
        });
  };
  const auto feed = [&](families::decoder::AttentionMixExperts ffn) {
    const bool split = key & ExpertDelta,
               fast = !split && (f.moe >= 0 || f.bmoe);
    families::decoder::Normalized(
        [&] {
          add(ffn.message ? "FfnMixStates" : "FfnMix", {x},
              {ffn.message ? mixed : h});
          if (ffn.message) {
            const bool fused = f.moe >= 0 && (key & WideCtl);
            add(fused ? "FfnCtlNorm" : "FfnCtl", {mixed, msg},
                {fused ? h : mixed});
            if (!fused)
              add("FfnRms", {mixed}, {h});
          }
        },
        [&] {
          add("RouterPrefill", {h}, {{"router"}});
          add("RouterTopK", {{"router"}}, {ids});
          if (fast) {
            add("MoeRoute", {ids}, {groups});
            if (f.bmoe)
              add("ExpertPlanes", {h}, {planes});
          }
          if (expert_start)
            *expert_start =
                block.next_message ? list.launches.size() : std::dynamic_extent;

          families::decoder::Mlp experts{};
          Launch dispatch{}, combine{};
          if (split)
            experts.gate = op("AdaptedExperts", {ids, h}, {expert});
          else if (fast) {
            experts.gate = op(f.bmoe ? "MoeGuBf16Wmma" : "MoeGuPrefill",
                              {groups, f.bmoe ? planes : h}, {act});
            experts.down = op(f.bmoe ? "MoeDownBf16Wmma" : "MoeDownPrefill",
                              {groups, act}, {expert});
          } else {
            dispatch = op("RouteBuild", {ids}, {groups});
            experts.gate = op("MoeGate", {groups, h}, {act});
            experts.activation = op("Situ", {act}, {act});
            experts.down = op("MoeDown", {groups, act}, {expert});
            combine = op("MoeCombine", {expert, ids}, {expert});
          }
          families::decoder::AppendMoe(list, std::move(dispatch),
                                       std::move(experts), std::move(combine));
        },
        [&] {
          add(fast ? "CapturePartials" : "CaptureHistory", {expert, hist},
              {hist}, 3);
          if (fast)
            add("MoeTail", {expert, hist, x}, {x, hist});
          else {
            add("Conv", {expert, hist}, {ao}, 1);
            add("ConvStateUpdate", {expert, hist}, {hist}, 3);
            add("Add", {ao, x}, {x});
          }
        });
  };
  block.Lower(mix, feed);
  return list;
}

inline core::plan::LaunchList PrefillPassList(const Inkling2Config& c,
                                              bool draft,
                                              bool inverse = false) {
  using namespace core::plan;
  const Buffer tokens{"tokens", 0, Format::kI32}, x{"hidden"}, bank{"bank"},
      pre{"prelude"};
  LaunchList list{{tokens}, {x}, {}};
  list.Unary("EmbedRows", tokens, x);
  list.Unary("EmbeddingNorm", x, x);
  list.Unary("InputRows", x, x);
  list.Unary("DenseItems", x, x);
  auto message = [&](std::string_view name, unsigned visit) {
    unsigned b = (c.PhysOfVisit(visit) - c.core_start) & 1;
    list.Unary(name, bank, {"message", b}, visit);
    auto& op = list.launches.back();
    op.lane = Lane::kSide;
    if (inverse)
      op.writes.push_back({"inverse_rms", b});
  };
  for (const auto block : c.Decoder().Layers()) {
    const auto v = block.ordinal;
    const auto [ip, slot] = block.position;
    if (block.starts_repeat_span && !block.position.repeated())
      list.Unary("SavePrelude", x, pre);
    else if (block.starts_repeat_span) {
      list.Unary("RestorePrelude", pre, bank, v);
      list.launches.back().reads.push_back(x);
      list.launches.back().writes.push_back(x);
      message("FirstMessage", v);
    }
    if (draft && DraftTap(slot) >= 0)
      list.Unary("DraftFeature", x, x, v);
    const Buffer history{"visit state", slot, Format::kBytes};
    list.inputs.push_back(history);
    list.outputs.push_back(history);
    list.Add("Layer", {x, history}, {x, history}, v);
    if (slot != ip) {
      auto& layer = list.launches.back();
      const unsigned b = (ip - c.core_start) & 1;
      layer.reads.push_back({"message", b});
      if (inverse)
        layer.reads.push_back({"inverse_rms", b});
      layer.join_before = true;
      if (block.next_message) {
        message("NextMessage", v + 1);
        list.Unary("ExpertTail", x, x, v);
      }
    }
    list.Unary("VisitEnd", x, x, v);
  }
  return list;
}
inline core::plan::LaunchList AdaptedExpertList(bool bf16, bool gate_terms,
                                                bool down_terms) {
  using namespace core::plan;
  const Buffer ids{"experts", 0, Format::kI32}, x{"input"}, g{"groups"},
      gu{"gate_up"}, a{"activation"}, y{"expert_output"}, out{"combined"};
  LaunchList list{{x, ids}, {out}, {}};
  const families::decoder::RowLaunch op{};
  families::decoder::AppendMoe(
      list, op(bf16 ? "Group" : "Sort", {ids}, {g}),
      {.gate = op(bf16 ? "BfGate" : "Gate", {g, x}, {gu}),
       .gate_term = op(gate_terms ? "GateTerms" : "", {gu, x, ids}, {gu}),
       .activation = op("Situ", {gu}, {a}),
       .down = op(bf16 ? "BfDown" : "Down", {g, a}, {y}),
       .down_term = op(down_terms ? "DownTerms" : "", {y, a, ids}, {y})},
      op("Combine", {ids, y}, {out}));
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
  if (key & ArgmaxRows)
    list.Unary("Argmax", logits, {"argmax"});
  if (key & SampleRows)
    list.Unary("Sample", logits, {"token"});
  if (key & CommitHistory)
    list.Unary("CommitHistory", history, history);
  if (key & InjectDraft)
    list.Unary("DraftInject", features, {"draft_context"});
  return list;
}
inline core::plan::LaunchList PrefillHeadList(bool logits, bool draft,
                                              bool terms) {
  using namespace core::plan;
  const Buffer x{"hidden"}, norm{"normed"}, logits_out{"logits"},
      feat{"features"};
  LaunchList list{{logits ? norm : x}, {logits ? logits_out : norm}, {}};
  if (logits) {
    list.Unary("HeadGemm", norm, logits_out);
    if (terms)
      list.Unary("HeadTerms", logits_out, logits_out);
    list.Unary("Softcap", logits_out, logits_out);
  } else {
    list.Unary("HeadMix", x, norm);
    list.Unary("HeadNorm", norm, norm);
    if (draft) {
      list.Unary("DraftCapture", norm, feat);
      list.Unary("DraftInject", feat, feat);
    }
  }
  return list;
}
}  // namespace gufo::models::inkling2
