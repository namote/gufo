#pragma once

#include <set>

#include "src/models/inkling2/decode_plan.hpp"
#include "tests/support/launch_plan.hpp"

inline void CheckDecodeLaunches() {
  namespace ink = gufo::models::inkling2;
  namespace fs = ink::fast;
  using namespace gufo::core::plan;
  using gufo::test::operator""_op;
  KernelTable kernels;
  ink::Inkling2Config c;
  std::array<fs::LayerTypes, 24> weights{};
  std::array<ink::DecodeSites, 24> sites{};
  for (unsigned i = 0; i < 24; ++i) {
    auto& w = weights[i];
    w.global = c.global_layer[i] = i % 6 == 5;
    w.q = w.k = w.v = w.rel = w.gate = w.out = w.sink = fs::kPlanBF16;
    if (w.global)
      w.kconv = w.vconv = fs::kPlanBF16;
    w.gate_up = w.down = i < 20 ? fs::kPlanNvfp4 : fs::kPlanMxfp8;
    sites[i].query_mix = i != 0;
  }
  const auto format =
      fs::PlanDecode(weights, fs::kPlanBF16, 2304, 1152, weights.size());
  for (bool compressed : {false, true}) {
    std::set<ink::DecodeShape> layouts;
    for (int rows = 1; rows <= 17; ++rows)
      for (int pass = 0; pass < 3; ++pass)
        for (int pf = 0; pf < 3; ++pf)
          layouts.insert(ink::DecodeShape::Of(
              rows, pass != 0, pass == 1, pf != 0, pf == 2 ? 8192 : 2048,
              ink::DecodeShape::Mask(c, format, compressed)));
    // No Q8 dense matrices. Only grouped experts depend on the step width.
    // Compressed global attention also ignores single-session verification.
    if (layouts.size() != (compressed ? 12U : 18U))
      throw std::logic_error("duplicate Inkling geometry");
  }
  for (auto pass : {PassShape{PassKind::kDecode, 1, 1, 128},
                    PassShape{PassKind::kDecode, 3, 3, 128},
                    PassShape{PassKind::kVerify, 9, 1, 128},
                    PassShape{PassKind::kVerify, 5, 2, 128},
                    PassShape{PassKind::kVerify, 17, 1, 8192}})
    for (bool kvarn : {false, true})
      for (bool attached : {false, true}) {
        const bool verify = pass.kind == PassKind::kVerify;
        auto key = ink::DecodeShape::Of(
            pass.rows, verify, pass.sessions == 1, attached, pass.context,
            ink::DecodeShape::Mask(c, format, kvarn));
        auto list = ink::DecodeLaunchList(c, format, sites, key, kvarn,
                                          attached, false);
        gufo::test::KernelTrace expected;
        unsigned layer = 0, slot = 0;
        int expected_forks = 0;
        auto expect = [&](std::initializer_list<gufo::test::TestKernel> ops) {
          for (auto family : ops) {
            const auto& op = list.launches.at(expected.size());
            if (op.layer != layer || op.shape.range != slot)
              throw std::runtime_error("decode visit bindings");
            if (family.first.starts_with("Touch")) {
              ++expected_forks;
              const auto weight = family.first == "TouchProjection" ? 0U
                                  : family.first == "TouchOutput"   ? 1U
                                                                    : 2U;
              if (op.lane != Lane::kSide || op.shape.cols != weight)
                throw std::logic_error("prefetch weight binding");
            }
            if (family.first.starts_with("Capture")) {
              const Buffer tap{"features", family.first == "CaptureOutput" ? 3U
                                           : slot == 5                     ? 0U
                                           : slot == 29                    ? 1U
                                                        : 2U};
              if (std::ranges::find(op.writes, tap) == op.writes.end())
                throw std::logic_error("DSpark feature buffer");
            }
            kernels.insert(family);
            expected.push_back(family.first);
          }
        };
        expect({"Embed"_op, "EmbedNorm"_op});
        for (unsigned visit = 0; visit < 48; ++visit) {
          const bool loop = visit >= 18 && visit < 42;
          layer = visit < 18   ? visit
                  : visit < 42 ? 6 + (visit - 18) % 12
                               : visit - 24;
          slot = loop ? visit + 6 : layer;
          const bool global = layer % 6 == 5;
          if (layer == 6) {
            expect({"Flush"_op});
            if (loop)
              expect({"SaveBank"_op, "RestorePrelude"_op, "Messages"_op});
            else
              expect({"SavePrelude"_op});
          }
          if (attached)
            expect({"TouchProjection"_op});
          if (global)
            expect({"Flush"_op});
          if (layer)
            expect({"MixAttention"_op});
          if (attached && (slot == 5 || slot == 29 || slot == 47))
            expect({"CaptureVisit"_op});
          if (layer == 0)
            expect({"AttentionNorm"_op});
          if (loop)
            expect({"ControllerAttention"_op, "ControllerAttentionNorm"_op});
          expect({"ProjectBf16"_op});
          if (attached && (!global || pass.context < 8192))
            expect({"TouchOutput"_op});
          const auto& kv_op = list.launches.at(expected.size());
          if (std::ranges::find(kv_op.writes,
                                Buffer{"kv", slot, Format::kF16}) ==
              kv_op.writes.end())
            throw std::runtime_error("decode KV slot");
          if (kvarn && global)
            expect({"PrepareKv"_op, "FlushKv"_op, "KvarnAttention"_op});
          else if (!verify)
            expect({"KvAttention"_op});
          else if (global && pass.sessions == 1)
            expect({"PrepareKv"_op, "VerifyAttentionRows"_op,
                    "VerifyAttentionTail"_op});
          else
            expect({"PrepareKv"_op, "VerifyAttention"_op});
          expect({"OutputBf16"_op});
          if (attached && visit != 47)
            expect({"TouchNext"_op});
          expect({"MixFfn"_op});
          if (loop)
            expect({"ControllerFfn"_op, "ControllerFfnNorm"_op});
          expect({"Router"_op});
          if (layer >= 20)
            expect({"RouteGroup"_op, "Bf16ExpertGate"_op, "ExpertSitu"_op,
                    "Bf16ExpertDown"_op, "CombineExperts"_op});
          else if (pass.rows >= 8 ||
                   (verify && pass.rows >= (pass.sessions == 1 ? 4U : 6U)))
            expect({"RouteGroup"_op, "QuantExpertInput"_op, "GroupedGate"_op,
                    "QuantExpertActivation"_op, "GroupedDown"_op});
          else
            expect({"ExpertGate"_op, "ExpertDown"_op});
          expect({"SaveResidual"_op});
        }
        layer = 24;
        slot = 0;
        expect({"OutputMix"_op, "OutputNorm"_op});
        if (attached)
          expect({"CaptureOutput"_op});
        expect({"HeadBf16"_op});
        const auto plan = BuildPlan(std::move(list), kernels);
        gufo::test::KernelTrace trace;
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
        if (trace != expected || forks != expected_forks ||
            joins != int(attached))
          throw std::runtime_error(
              "decode launch order or prefetch synchronization");
        std::vector<unsigned> captures(c.Decoder().Visits());
        for (const auto& op : plan)
          for (const auto& b : op.writes) {
            if (b.slot.starts_with("verify_") || b.slot.ends_with("_history")) {
              if (verify != b.slot.starts_with("verify_"))
                throw std::logic_error(
                    "incorrect convolution update destination");
              ++captures.at(b.index);
            }
          }
        if (!std::ranges::all_of(captures,
                                 [](auto count) { return count == 4; }))
          throw std::logic_error("missing convolution update");
        // The same tiling policy drives the bound attention family. Each
        // singleton tail uses the ordinary kernel after all shared-KV row
        // groups.
        unsigned first = 0;
        auto tile = [&](std::size_t i, int n) {
          if (i != first || n != std::min(8U, pass.rows - first))
            throw std::runtime_error("decode attention tile extent");
          first += n;
        };
        ink::DecodeTiles<ink::TileRange::kShared>(pass.rows, tile);
        ink::DecodeTiles<ink::TileRange::kTail>(pass.rows, tile);
        if (first != pass.rows)
          throw std::runtime_error("decode untiled rows");
      }
  // Q8, generic and adapted layers can coexist in the same checkpoint.
  auto mixed = format;
  mixed.head_fast = true;
  mixed.head_bf16 = false;
  mixed.layer[1] = {
      .proj = true, .tiny = true, .oproj = true, .moe = fs::kPlanMoeQ8};
  mixed.layer[2] = {};
  sites[3].inputs = sites[3].output = sites[3].experts = true;
  for (auto extra :
       {"ProjectQ8"_op,         "QuantInputs"_op,       "ProjectMma"_op,
        "OutputQ8"_op,          "QuantOutput"_op,       "OutputMma"_op,
        "ExpertGate"_op,        "ExpertDown"_op,        "QuantHead"_op,
        "HeadMma"_op,           "HeadRuns"_op,          "ProjectMatrix"_op,
        "TinyMatrix"_op,        "OutputMatrix"_op,      "RouteBuild"_op,
        "GenericExpertGate"_op, "GenericExpertDown"_op, "InputTerms"_op,
        "OutputTerms"_op,       "ExpertRuns"_op})
    kernels.insert(extra);
  for (unsigned rows : {1U, 8U, 9U}) {
    const auto key =
        ink::DecodeShape::Of(rows, false, false, false, 128,
                             ink::DecodeShape::Mask(c, mixed, false));
    const auto plan = BuildPlan(
        ink::DecodeLaunchList(c, mixed, sites, key, false, false, rows == 1),
        kernels);
    gufo::test::KernelTrace trace;
    ExecutePlan(plan, &trace);
    auto visit = [&](unsigned layer) {
      std::vector<std::string_view> calls;
      for (unsigned i = 0; i < plan.size(); ++i)
        if (plan[i].layer == layer)
          calls.push_back(trace[i]);
      return calls;
    };
    auto has = [](const auto& calls, auto name) {
      return std::ranges::find(calls, name) != calls.end();
    };
    auto q8 = visit(1), fallback = visit(2), adapted = visit(3),
         head = visit(24);
    if (!has(q8, rows > 8 ? "ProjectMma" : "ProjectQ8") ||
        !has(q8, rows > 8 ? "OutputMma" : "OutputQ8") ||
        !has(q8, rows >= 8 ? "GroupedGate" : "ExpertGate") ||
        !has(q8, rows >= 8 ? "GroupedDown" : "ExpertDown") ||
        !has(head, rows == 1 ? "HeadRuns" : "HeadMma"))
      throw std::runtime_error("mixed-format row-class selection");
    if (std::ranges::count(fallback, "ProjectMatrix") != 5 ||
        !has(fallback, "TinyMatrix") || !has(fallback, "OutputMatrix") ||
        !has(fallback, "GenericExpertGate") ||
        !has(fallback, "GenericExpertDown") || !has(adapted, "InputTerms") ||
        !has(adapted, "OutputTerms") || !has(adapted, "ExpertRuns"))
      throw std::runtime_error("mixed-format layer binding");
  }
}
