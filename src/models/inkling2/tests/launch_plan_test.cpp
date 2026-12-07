#include "src/models/inkling2/launch_plan.hpp"

#include "src/core/text/block_program.hpp"
#include "src/models/inkling2/dspark_injection.hpp"
#include "src/models/inkling2/dspark_proposal_plan.hpp"
#include "src/models/inkling2/kvarn_layout.hpp"
#include "src/models/inkling2/tests/decode_launch_checks.hpp"

namespace {
namespace ink = gufo::models::inkling2;
using namespace gufo::core::plan;
using gufo::test::operator""_op;
using Names = std::vector<gufo::test::TestKernel>;
void CheckOrder(LaunchList list, const Names& expected, unsigned windows = 0,
                std::size_t split = std::dynamic_extent) {
  BlockTable kernels;
  for (const auto& [name, kernel] : expected)
    kernels.try_emplace(name, kernel);
  const auto cut = std::min(split, list.launches.size());
  const BlockProgram program({std::move(list), {0, cut}}, kernels);
  gufo::test::KernelTrace trace;
  unsigned forks = 0, joins = 0;
  if (!ExecutePlan(
          program.Segment(0, 1), &trace,
          [&] {
            ++forks;
            return true;
          },
          [&] {
            ++joins;
            return true;
          }) ||
      !ExecutePlan(program.Segment(1, 2), &trace) || forks != windows ||
      joins != windows ||
      !std::ranges::equal(trace, expected, {}, std::identity{},
                          &gufo::test::TestKernel::first))
    throw std::logic_error("unexpected Inkling launch sequence");
}
void Proposal(bool bf, bool head) {
  constexpr unsigned lanes = 2, layers = 3;
  auto list = ink::dsp::ProposalBlock(lanes, layers, bf, head, 3);
  Names expected{"embed"_op};
  for (unsigned l = 0; l < layers; ++l) {
    const auto project = [&](ink::dsp::Projection role,
                             gufo::test::TestKernel kernel) {
      const auto& op = list.launches.at(expected.size());
      if (op.layer != l || op.shape.range != static_cast<unsigned>(role))
        throw std::logic_error("wrong proposal matrix group");
      expected.push_back(kernel);
    };
    using enum ink::dsp::Projection;
    project(Qkv, bf ? "qkv_bf16"_op : "qkv_q8"_op);
    for (unsigned g = 0; g < lanes; ++g) {
      for (auto stage : {"qk_rope"_op, bf ? "attn_f32"_op : "attn_f16"_op}) {
        const auto& op = list.launches.at(expected.size());
        if (op.layer != l || op.shape.range != g)
          throw std::logic_error("wrong proposal session or layer");
        expected.push_back(stage);
      }
    }
    project(AttentionOut, bf ? "out_bf16"_op : "out_q8"_op);
    expected.push_back("ffn_norm"_op);
    project(GateUp, bf ? "gate_bf16"_op : "gate_q8"_op);
    expected.push_back(bf ? "swiglu_f32"_op : "swiglu_f16"_op);
    project(Down, bf ? "down_bf16"_op : "down_q8"_op);
    expected.push_back("next_norm"_op);
  }
  expected.insert(expected.end(),
                  {head ? "head_bf16"_op : "head_q8"_op, "head_delta"_op});
  expected.push_back("reset_state"_op);
  for (unsigned i = 1; i <= 3; ++i) {
    if (list.launches.at(expected.size()).layer != i)
      throw std::logic_error("wrong proposal depth");
    expected.insert(expected.end(),
                    {"markov"_op, bf ? "lr_bf16"_op : "lr_q8"_op, "select"_op});
  }
  CheckOrder(std::move(list), expected);
}
void Prefill(bool q8, bool compressed, bool terms, unsigned rows,
             bool half = true, bool mixed = false) {
  ink::Inkling2Weights w;
  if (mixed) {
    w.config.n_expert = 161;
    w.config.n_expert_used = 5;
  }
  const auto& c = w.config;
  Names pass{"EmbedRows"_op, "EmbeddingNorm"_op, "InputRows"_op,
             "DenseItems"_op};
  for (unsigned v = 0; v < c.Decoder().Visits(); ++v) {
    unsigned ip = c.PhysOfVisit(v);
    auto& l = w.layers[ip];
    const bool loop = c.IsCore(ip) && ip != v,
               global = w.config.global_layer[ip] = ip % 6 == 5;
    l.attn_res_query.data = ip ? &c : nullptr;
    auto slot = loop ? c.n_phys + v - c.core_end : ip;
    if (v == c.core_start)
      pass.push_back("SavePrelude"_op);
    else if (loop && ip == c.core_start)
      pass.insert(pass.end(), {"RestorePrelude"_op, "FirstMessage"_op});
    if (slot == 5 || slot == 29 || slot == 47)
      pass.push_back("DraftFeature"_op);
    pass.push_back("Layer"_op);
    if (loop && ip + 1 < c.core_end)
      pass.insert(pass.end(), {"NextMessage"_op, "ExpertTail"_op});
    pass.push_back("VisitEnd"_op);
    ink::fast::LayerPlan f{};
    f.proj = f.oproj = q8;
    const bool generic = mixed && ip == 11;
    f.bproj = f.boproj = !q8 && !generic;
    f.tiny = !generic;
    f.bmoe = ip >= 20;
    f.moe = (f.bmoe || generic) ? -1 : ink::fast::kPlanMoeNvfp4;
    const bool wide = half && rows >= 512;
    const unsigned key =
        (wide ? ink::WideCtl : 0U) |
        (terms ? (ink::PlainKv | ink::PlainOutput | ink::ExpertDelta) : 0U);
    std::size_t split_at;
    auto list = ink::PrefillVisitList(w, v, f, compressed, terms, terms, key,
                                      &split_at);
    Names expected;
    auto add = [&](std::initializer_list<gufo::test::TestKernel> ops) {
      expected.insert(expected.end(), ops);
    };
    if (ip)
      add({loop ? "MixStates"_op : "Mix"_op});
    const bool fused = loop && q8 && wide && !terms;
    if (loop)
      add({fused ? "CtlNorm"_op : "CtlPrefill"_op});
    if ((loop || !ip) && !fused)
      expected.insert(expected.end(), global || loop ? 3 : 1, "RmsNorm"_op);
    // All three K/V/relative projections share the side stream. The
    // first consumer waits once after Q and gate on the main stream.
    if (q8) {
      auto offset = expected.size();
      for (unsigned index : {2U, 3U, 4U}) {
        const auto& op = list.launches.at(offset++);
        if (op.shape.range != index || op.lane != Lane::kSide)
          throw std::logic_error("wrong Q8 side projection");
      }
      for (unsigned j = 0; j < (global ? 3U : 1U); ++j)
        if (list.launches.at(offset++).lane != Lane::kSide)
          throw std::logic_error("wrong skinny projection lane");
      for (unsigned index : {0U, 1U}) {
        const auto& op = list.launches.at(offset++);
        if (op.shape.range != index || op.lane != Lane::kMain)
          throw std::logic_error("wrong Q8 main projection");
      }
      if (!list.launches.at(offset).join_before)
        throw std::logic_error("projection consumer missing join");
    }
    if (q8) {
      add({"GemmDense"_op, "GemmDense"_op, "GemmDense"_op});
      expected.insert(expected.end(), global ? 3 : 1, "SkinnyPrefill"_op);
      add({"GemmDense"_op, "GemmDense"_op});
    } else if (generic) {
      for (unsigned i : {0U, 2U, 3U, 4U, 1U}) {
        if (list.launches.at(expected.size()).shape.range != i)
          throw std::logic_error("generic projection matrix");
        expected.push_back("Gemm"_op);
      }
    } else {
      expected.insert(expected.end(), global || loop ? 3 : 1, "SplitBf16"_op);
      add({"GemmBf16WmmaMulti"_op});
    }
    if (terms)
      add({"InputTerms"_op});
    if (!q8)
      expected.insert(expected.end(), global ? 3 : 1,
                      generic ? "TinyGemm"_op : "SkinnyPrefill"_op);
    if (global && compressed)
      add({"KvarnPack"_op});
    add({"AttnPrefill"_op});
    if (global && compressed)
      add({"KvarnQuantizeGroups"_op, "KvarnStoreChunk"_op});
    add({"CaptureHistory"_op, "CaptureHistory"_op, "ConvStateUpdate"_op,
         "ConvStateUpdate"_op});
    if (q8 || generic)
      add({terms || generic ? "OutputGemm"_op : "OutputDense"_op});
    else
      add({"OutputPlanes"_op, "OutputWmma"_op});
    if (terms)
      add({"OutputTerms"_op});
    add({"CaptureHistory"_op});
    if (ip % 6 == 0)
      add({"Conv"_op, "ConvStateUpdate"_op, "SaveBlock"_op});
    else
      add({"ConvAdd"_op});
    add({"CancelPoint"_op, loop ? "FfnMixStates"_op : "FfnMix"_op});
    if (loop) {
      if (wide && f.moe >= 0)
        add({"FfnCtlNorm"_op});
      else
        add({"FfnCtl"_op, "FfnRms"_op});
    }
    add({"RouterPrefill"_op, "RouterTopK"_op});
    if (!terms && !generic) {
      add({"MoeRoute"_op});
      if (f.bmoe)
        add({"ExpertPlanes"_op});
    }
    if (split_at !=
        (loop && ip + 1 < c.core_end ? expected.size() : std::dynamic_extent))
      throw std::logic_error("incorrect expert tail overlap");
    if (terms || generic) {
      if (terms)
        add({"AdaptedExperts"_op});
      else
        add({"RouteBuild"_op, "MoeGate"_op, "Situ"_op, "MoeDown"_op,
             "MoeCombine"_op});
      add({"CaptureHistory"_op, "Conv"_op, "ConvStateUpdate"_op, "Add"_op});
    } else
      add({f.bmoe ? "MoeGuBf16Wmma"_op : "MoeGuPrefill"_op,
           f.bmoe ? "MoeDownBf16Wmma"_op : "MoeDownPrefill"_op,
           "CapturePartials"_op, "MoeTail"_op});
    const Buffer kv{"kv", slot, Format::kF16};
    if (std::ranges::find(list.outputs, kv) == list.outputs.end())
      throw std::logic_error("wrong KV history slot");
    CheckOrder(std::move(list), expected, q8, split_at);
  }
  auto outer = ink::PrefillPassList(c, true, rows >= 1024);
  for (const auto& op : outer.launches) {
    const bool loop = op.layer >= 18 && op.layer < 42;
    if (op.kernel == "Layer" && op.join_before != loop)
      throw std::logic_error("incorrect message join");
    if (op.kernel == "Layer" && !loop)
      continue;
    if (op.kernel != "FirstMessage" && op.kernel != "NextMessage" &&
        op.kernel != "Layer")
      continue;
    const auto ping = (op.layer - 18) % 2;
    const Buffer msg{"message", ping}, inv{"inverse_rms", ping};
    const auto& args = op.join_before ? op.reads : op.writes;
    if ((op.lane == Lane::kSide) != (op.kernel != "Layer") || !loop ||
        std::ranges::find(args, msg) == args.end() ||
        (std::ranges::find(args, inv) != args.end()) != (rows >= 1024))
      throw std::logic_error(
          "incorrect message double buffer or inverse RMS binding");
  }
  CheckOrder(std::move(outer), pass, 24);
  CheckOrder(
      ink::PrefillHeadList(false, true, false),
      {"HeadMix"_op, "HeadNorm"_op, "DraftCapture"_op, "DraftInject"_op});
  CheckOrder(ink::PrefillHeadList(true, false, terms),
             terms ? Names{"HeadGemm"_op, "HeadTerms"_op, "Softcap"_op}
                   : Names{"HeadGemm"_op, "Softcap"_op});
}
}  // namespace
int main() {
  CheckDecodeLaunches();
  Prefill(false, true, false, 512, true, true);
  // Decode and verify may request argmax, a sample, both, or only logits.
  for (bool argmax : {false, true})
    for (bool sample : {false, true})
      for (bool draft : {false, true}) {
        Names expected;
        if (argmax)
          expected.push_back("Argmax"_op);
        if (sample)
          expected.push_back("Sample"_op);
        if (draft)
          expected.push_back("DraftInject"_op);
        CheckOrder(ink::RowOutputList((argmax ? ink::ArgmaxRows : 0U) |
                                      (sample ? ink::SampleRows : 0U) |
                                      (draft ? ink::InjectDraft : 0U)),
                   expected);
      }
  static_assert(ink::KvarnRecordRows(512) + 1 == 4 &&
                ink::KvarnRecordRows(1024) - ink::KvarnRecordRows(512) == 4);

  for (bool bf : {false, true}) {
    for (bool head : {false, true})
      Proposal(bf, head);
    for (bool batch : {false, true}) {
      Names expected;
      expected.emplace_back("Mix"_op);
      if (!batch)
        expected.emplace_back("Checkpoint"_op);
      for (unsigned l = 0; l < 3; ++l) {
        if (bf || batch)
          expected.emplace_back(bf ? "KVbf16"_op : "KVq8"_op);
        else
          expected.insert(expected.end(), {"KeyDense"_op, "ValueDense"_op});
        expected.emplace_back("Store"_op);
      }
      expected.emplace_back("Markov"_op);
      CheckOrder(ink::InjectionList(3, bf, batch), expected);
    }
    CheckOrder(ink::AdaptedExpertList(bf, true, true),
               {bf ? "Group"_op : "Sort"_op, bf ? "BfGate"_op : "Gate"_op,
                "GateTerms"_op, "Situ"_op, bf ? "BfDown"_op : "Down"_op,
                "DownTerms"_op, "Combine"_op});
  }
  for (bool q8 : {false, true})
    for (bool kv : {false, true})
      for (bool terms : {false, true}) {
        Prefill(q8, kv, terms, 37);
        Prefill(q8, kv, terms, 512);
        Prefill(q8, kv, terms, 512, false);
        Prefill(q8, kv, terms, 1024);
      }
}
