#include "src/models/inkling2/launch_plan.hpp"

#include "tests/support/launch_plan.hpp"

namespace {
namespace ink = gufo::models::inkling2;
namespace fs = ink::fast;
using namespace gufo::core::plan;

// Family launcher entry points observed by Ubatch / BuildDecode. MixStates is
// the generic kk::Mix, while Mix is the fast residual/norm family fs::Mix.
constexpr auto names = std::to_array<std::string_view>({"EmbedRows",
                                                        "RmsNorm",
                                                        "ConvResid",
                                                        "Copy",
                                                        "Mix",
                                                        "CtlGate",
                                                        "CtlApplyRms",
                                                        "Rms",
                                                        "GemvBf16",
                                                        "KvPrep",
                                                        "AttnDecode",
                                                        "AttnDecodeRows",
                                                        "KvAttnDecode",
                                                        "Router",
                                                        "MoeRouteGroup",
                                                        "MoeGemvBf16",
                                                        "Situ",
                                                        "MoeCombine",
                                                        "MoeGuDown",
                                                        "MoeQuantGrouped",
                                                        "MoeGuGrouped",
                                                        "MoeDownGrouped",
                                                        "MixStates",
                                                        "CtlPrefill",
                                                        "SplitBf16",
                                                        "GemmBf16WmmaMulti",
                                                        "SkinnyPrefill",
                                                        "AttnPrefill",
                                                        "ConvStateUpdate",
                                                        "GemmBf16Wmma",
                                                        "Conv",
                                                        "ConvAdd",
                                                        "RouterPrefill",
                                                        "TopkPrefill",
                                                        "MoeRoute",
                                                        "MoeGuBf16Wmma",
                                                        "MoeGuPrefill",
                                                        "MoeDownBf16Wmma",
                                                        "MoeDownPrefill",
                                                        "MoeTail",
                                                        "Softcap",
                                                        "KvarnPack",
                                                        "KvarnQuantizeGroups",
                                                        "KvarnStoreChunk",
                                                        "KvarnFlushRows",
                                                        "KvarnAttnDecode"});

void Check(PassShape pass, bool half_controllers = true,
           ink::KvType kv_type = ink::KvType::kFp16) {
  ink::Inkling2Config c;
  std::array<fs::LayerTypes, ink::Inkling2Config::kPhysLayers> weights{};
  for (unsigned i = 0; i < weights.size(); ++i) {
    auto& t = weights[i];
    t.global = c.global_layer[i] = i % 6 == 5;
    t.q = t.k = t.v = t.gate = t.rel = t.out = t.sink = fs::kPlanBF16;
    if (t.global)
      t.kconv = t.vconv = fs::kPlanBF16;
    t.gate_up = t.down = i < 20 ? fs::kPlanNvfp4 : fs::kPlanMxfp8;
  }
  const auto plan = ink::PlanBf16Text(
      c, fs::PlanDecode(weights, fs::kPlanBF16, 2304, 1152),
      {.batch = 8, .draft = 16, .context = 2048}, pass,
      gufo::test::KernelTableFor(names), kv_type, half_controllers);
  if (pass.kind == PassKind::kVerify) {
    std::vector<unsigned> captures(c.n_visits);
    for (const auto& op : plan)
      for (const Buffer& b : op.writes) {
        if (b.slot.ends_with("_history"))
          throw std::runtime_error("verify overwrites history");
        if (b.slot.starts_with("verify_"))
          ++captures.at(b.index);
      }
    if (!std::ranges::all_of(captures, [](auto n) { return n == 4; }))
      throw std::runtime_error("missing verification convolution captures");
  }
  std::vector<size_t> trace;
  int forks = 0, joins = 0;
  ExecutePlan(
      plan, &trace,
      [&] {
        ++forks;
        return true;
      },
      [&] {
        ++joins;
        return true;
      });
  if (forks != (pass.kind == PassKind::kPrefill ? 24 : 0) || forks != joins)
    throw std::runtime_error("incorrect side-stream schedule");
  size_t cursor = 0;
  unsigned layer = 0;
  const auto expect = [&](std::initializer_list<std::string_view> calls) {
    for (auto name : calls) {
      if (cursor >= trace.size() || names.at(trace[cursor]) != name ||
          plan[cursor].layer != layer)
        throw std::runtime_error("Inkling visit " + std::to_string(layer) +
                                 " expected " + std::string(name));
      ++cursor;
    }
  };
  expect({"EmbedRows", "RmsNorm"});
  // 6 prelude, 12 core layers visited three times, 6 coda. KV/conv history
  // slots distinguish repeated visits even though they share physical weights.
  constexpr unsigned physical[] = {
      0,  1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11, 12, 13, 14, 15,
      16, 17, 6,  7,  8,  9,  10, 11, 12, 13, 14, 15, 16, 17, 6,  7,
      8,  9,  10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23};
  const bool pf = pass.kind == PassKind::kPrefill,
             verify = pass.kind == PassKind::kVerify;
  const auto message = [&] {
    const auto& op = plan.at(cursor);
    if (op.lane != Lane::kSide ||
        op.writes.size() != (pass.rows >= 1024 ? 2U : 1U))
      throw std::runtime_error("wrong message lane or inverse RMS binding");
    expect({"MixStates"});
  };
  for (unsigned visit = 0; visit < std::size(physical); ++visit) {
    layer = physical[visit];
    const bool loop = visit >= 18 && visit < 42, global = layer % 6 == 5;
    if (layer == 6) {
      if (!pf)
        expect({"ConvResid"});
      expect({"Copy"});
      if (loop) {
        if (pf)
          message();
        else
          expect({"Copy", "Mix"});
      }
    }
    if (global && !pf)
      expect({"ConvResid"});
    if (layer == 0)
      expect({pf ? "RmsNorm" : "Rms"});
    else {
      if (plan.at(cursor).join_before != (pf && loop))
        throw std::runtime_error("unexpected message join");
      expect({pf && loop ? "MixStates" : "Mix"});
    }
    if (loop) {
      if (pf)
        expect({"CtlPrefill", "RmsNorm", "RmsNorm", "RmsNorm"});
      else
        expect({"CtlGate", "CtlApplyRms"});
    }
    if (pf) {
      expect({"SplitBf16"});
      if (loop || global)
        expect({"SplitBf16", "SplitBf16"});
      expect({"GemmBf16WmmaMulti", "SkinnyPrefill"});
      if (global)
        expect({"SkinnyPrefill", "SkinnyPrefill"});
    } else
      expect({"GemvBf16"});
    const bool compressed = global && ink::IsKvarn(kv_type);
    const Buffer kv{"kv", loop ? visit + 6 : layer, Format::kF16};
    const auto& kv_args =
        pf && compressed ? plan.at(cursor).reads : plan.at(cursor).writes;
    if (std::ranges::find(kv_args, kv) == kv_args.end())
      throw std::runtime_error("incorrect KV slot");
    if (pf) {
      if (compressed)
        expect({"KvarnPack"});
      expect({"AttnPrefill"});
      if (compressed) {
        // 512 rows ending at 1024 cross four complete 128-row groups.
        if (pass.rows == 512) {
          if (plan.at(cursor).shape.rows != 4 ||
              plan.at(cursor).shape.first_row != 4)
            throw std::runtime_error("incorrect KVarN group extent");
          expect({"KvarnQuantizeGroups"});
        }
        expect({"KvarnStoreChunk"});
      }
      expect(
          {"ConvStateUpdate", "ConvStateUpdate", "SplitBf16", "GemmBf16Wmma"});
      if (layer % 6 == 0)
        expect({"Conv", "ConvStateUpdate"});
      else
        expect({"ConvAdd"});
      expect({loop ? "MixStates" : "Mix"});
      if (loop) {
        expect({"CtlPrefill"});
        if (!half_controllers || pass.rows < 512)
          expect({"RmsNorm"});
      }
      expect({"RouterPrefill", "TopkPrefill", "MoeRoute"});
      if (layer >= 20)
        expect({"SplitBf16"});
      if (loop && layer < 17) {
        ++layer;
        message();
        --layer;
      }
      if (layer < 20)
        expect({"MoeGuPrefill", "MoeDownPrefill"});
      else
        expect({"MoeGuBf16Wmma", "MoeDownBf16Wmma"});
      expect({"MoeTail"});
    } else {
      if (verify || compressed) {
        expect({"KvPrep"});
        if (compressed)
          expect({"KvarnFlushRows"});
        for (uint32_t i = 0; i < pass.rows; i += 8) {
          const auto n = std::min(8U, pass.rows - i);
          if (plan.at(cursor).shape.first_row != i ||
              plan[cursor].shape.rows != n)
            throw std::runtime_error("incorrect attention row extent");
          expect({compressed ? "KvarnAttnDecode"
                             : (global && pass.sessions == 1 && n > 1
                                    ? "AttnDecodeRows"
                                    : "AttnDecode")});
        }
      } else
        expect({"KvAttnDecode"});
      expect({"GemvBf16", "Mix"});
      if (loop)
        expect({"CtlGate", "CtlApplyRms"});
      expect({"Router"});
      if (layer >= 20)
        expect({"MoeRouteGroup", "MoeGemvBf16", "Situ", "MoeGemvBf16",
                "MoeCombine"});
      else if (pass.rows >= 8 ||
               (verify && pass.rows >= (pass.sessions == 1 ? 4U : 6U)))
        expect({"MoeRouteGroup", "MoeQuantGrouped", "MoeGuGrouped",
                "MoeQuantGrouped", "MoeDownGrouped"});
      else
        expect({"MoeGuDown"});
    }
  }
  layer = 24;
  expect({pf ? "MixStates" : "Mix", "RmsNorm", "GemvBf16"});
  if (pf)
    expect({"Softcap"});
  if (cursor != plan.size())
    throw std::runtime_error("unexpected trailing launches");
}
}  // namespace

int main() {
  Check({PassKind::kPrefill, 37, 1, 128});
  Check({PassKind::kPrefill, 512, 1, 1024});
  Check({PassKind::kPrefill, 512, 1, 1024}, false);
  Check({PassKind::kPrefill, 1024, 1, 1024});
  Check({PassKind::kDecode, 1, 1, 128});
  Check({PassKind::kDecode, 3, 3, 128});
  Check({PassKind::kVerify, 9, 1, 128});
  Check({PassKind::kVerify, 5, 2, 128});
  for (auto pass : {PassShape{PassKind::kPrefill, 512, 1, 1024},
                    PassShape{PassKind::kDecode, 1, 1, 128},
                    PassShape{PassKind::kVerify, 9, 1, 128}})
    Check(pass, true, ink::KvType::kKvarnK6V6);
}
