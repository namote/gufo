#pragma once

#include <compare>

#include "src/core/adapt/add_term_plan.hpp"
#include "src/models/qwen4exp/route_policy.hpp"

namespace gufo::models::qwen4exp {

enum class GdnInput { kReady, kPacked, kConvolved, kGroup, kSeparate };
enum class GdnAlpha { kReady, kMain, kSide, kFused };
enum class GdnOutput {
  kNone,
  kFloat,
  kRotated,
  kPrefillRotated,
  kQ8,
  kTiled,
  kHalf,
  kHalfPadded
};

// The layer's resident formats and eligible kernel shapes, established at load.
struct GdnGeometry {
  unsigned hidden{}, channels{}, value{}, alpha_rows{}, out_rows{};
  GdnInput input{};
  route::SsmConv conv{};
  route::SsmOutF16 half{};
  bool plain_alpha{}, fused_alpha{}, tiled{}, q8{}, decode_rotate{},
      prefill_rotate{};
  bool side{};
  unsigned q8_inputs{};         // bit 0: qkv, bit 1: gate
  bool prefill_unrotated[2]{};  // plain / already convolved
  auto operator<=>(const GdnGeometry&) const = default;
};

// Only pass/operand properties belong in the execution key. Row counts within
// a bin share their launches. The current row count travels in the call frame.
enum GdnPassBit : unsigned {
  kGdnPrefill = 1,
  kGdnWide = 2,
  kGdnPadded = 4,
  kGdnFits = 8,
  kGdnVerify = 16,
  kGdnReady = 32,
  kGdnProject = 64,
  kGdnRotationSpace = 128,
  kGdnTerms = 256,
  kGdnAdaptInput = 512,
  kGdnAdaptAlpha = 1024,
  kGdnAdaptOutput = 2048,
};

struct GdnRecipe {
  GdnInput input;
  GdnAlpha alpha;
  GdnOutput output;
  bool terms, row_split;
  unsigned q8_inputs;
  auto operator<=>(const GdnRecipe&) const = default;
};

inline GdnRecipe SelectGdnPlan(const GdnGeometry& g, unsigned key) {
  const bool prefill = key & kGdnPrefill, wide = key & kGdnWide;
  const bool matrix = wide || prefill, verify = key & kGdnVerify;
  auto input = key & kGdnReady ? GdnInput::kReady : g.input;
  if (input == GdnInput::kPacked && g.conv != route::SsmConv::kNone &&
      prefill && wide && !verify && (key & kGdnFits) && !(key & kGdnAdaptInput))
    input = GdnInput::kConvolved;
  const auto alpha =
      input == GdnInput::kReady ? GdnAlpha::kReady
      : input == GdnInput::kGroup && g.plain_alpha && !matrix && g.side
          ? GdnAlpha::kSide
      : g.fused_alpha && !matrix && !(key & kGdnAdaptAlpha) ? GdnAlpha::kFused
                                                            : GdnAlpha::kMain;
  auto output = GdnOutput::kFloat;
  if (!(key & kGdnProject))
    output = GdnOutput::kNone;
  else if (!(key & kGdnAdaptOutput)) {
    if (matrix && (key & kGdnFits) && g.tiled)
      output = g.half == route::SsmOutF16::kNone ? GdnOutput::kTiled
               : key & kGdnPadded                ? GdnOutput::kHalfPadded
                                                 : GdnOutput::kHalf;
    else if (!matrix && g.q8)
      output = GdnOutput::kQ8;
    else if (!matrix && g.decode_rotate)
      output = GdnOutput::kRotated;
    else if (prefill && g.prefill_rotate && (key & kGdnRotationSpace) &&
             (verify || !g.prefill_unrotated[input == GdnInput::kConvolved]))
      output = GdnOutput::kPrefillRotated;
  }
  return {input,
          alpha,
          output,
          input != GdnInput::kReady && bool(key & kGdnTerms),
          matrix && !verify,
          input == GdnInput::kSeparate && !matrix ? g.q8_inputs : 0U};
}

inline std::vector<core::plan::BoundLaunch> BuildGdnPlan(
    const GdnGeometry& g, GdnRecipe recipe,
    const core::plan::KernelTable& kernels) {
  using namespace core::plan;
  const Buffer mixed{"mixed"}, quant{"mixed.q8", 0, Format::kQ8},
      half{"mixed.f16", 0, Format::kF16}, qkv{"qkv"}, z{"z"}, ab{"alpha_beta"},
      state{"state", 0, Format::kBytes}, history{"history"}, block{"block"},
      convolved{"conv_scratch"};
  const auto output = recipe.output;
  const Buffer rows{"gdn_out"};
  std::vector<Buffer> output_rows{rows};
  if (output == GdnOutput::kTiled)
    output_rows = {{"x_q8t", 0, Format::kQ8}};
  else if (output == GdnOutput::kHalf || output == GdnOutput::kHalfPadded)
    output_rows = {{"gdn_out", 0, Format::kF16}};
  else if (output == GdnOutput::kQ8)
    output_rows.push_back({"gdn_q8_1", 0, Format::kQ8});
  else if (output == GdnOutput::kRotated ||
           output == GdnOutput::kPrefillRotated)
    output_rows.push_back({"ssm_out.rotated", 0, Format::kF16});
  LaunchList graph{{mixed, state, history}, {}, {}};
  const auto add = [&](std::string_view name, std::vector<Buffer> reads,
                       std::vector<Buffer> writes, unsigned cols,
                       unsigned inner = 0, Lane lane = Lane::kMain,
                       bool join = false) {
    graph.launches.push_back({name, Shape::PassRows(cols, inner),
                              std::move(reads), std::move(writes), 0, lane,
                              join});
  };
  if (recipe.alpha == GdnAlpha::kSide)
    add("side_alpha", {mixed}, {ab}, g.alpha_rows, g.hidden, Lane::kSide);
  switch (recipe.input) {
    case GdnInput::kReady:
      graph.inputs.insert(graph.inputs.end(), {qkv, z, ab});
      break;
    case GdnInput::kConvolved:
      add("half_input", {mixed}, {half}, g.hidden);
      add("convolve", {half, history}, {qkv, z, convolved},
          g.channels + g.value, g.hidden);
      break;
    case GdnInput::kPacked:
      add("packed", {mixed}, {qkv, z}, g.channels + g.value, g.hidden);
      break;
    case GdnInput::kGroup:
      add("grouped", {mixed}, {qkv, z}, g.channels + g.value, g.hidden);
      break;
    case GdnInput::kSeparate:
      if (recipe.q8_inputs)
        add("quantize", {mixed}, {quant}, g.hidden);
      add(recipe.q8_inputs & 1 ? "qkv_q8" : "qkv",
          {recipe.q8_inputs & 1 ? quant : mixed}, {qkv}, g.channels, g.hidden);
      add(recipe.q8_inputs & 2 ? "gate_q8" : "gate",
          {recipe.q8_inputs & 2 ? quant : mixed}, {z}, g.value, g.hidden);
      break;
  }
  if (output != GdnOutput::kNone)
    add("prefetch", {}, {}, g.hidden);
  if (recipe.alpha == GdnAlpha::kMain)
    add("alpha", {mixed}, {ab}, g.alpha_rows, g.hidden);
  if (recipe.terms) {
    std::vector<Buffer> operands{qkv, z};
    if (recipe.alpha == GdnAlpha::kMain)
      operands.push_back(ab);
    auto reads = operands;
    reads.push_back(mixed);
    adapt::AppendAddTerm(graph, adapt::AddTerm::kLora,
                         {"terms", Shape::PassRows(g.hidden), std::move(reads),
                          std::move(operands)});
  }
  if (recipe.alpha == GdnAlpha::kFused)
    add("alpha", {mixed}, {ab}, g.alpha_rows, g.hidden);
  std::vector<Buffer> recurrence_inputs{qkv, z, ab, state, history};
  if (recipe.input == GdnInput::kConvolved)
    recurrence_inputs.push_back(convolved);
  auto writes = output_rows;
  writes.insert(writes.end(), {state, history});
  add("recurrence", std::move(recurrence_inputs), std::move(writes), g.value,
      g.channels, Lane::kMain, recipe.alpha == GdnAlpha::kSide);
  if (output != GdnOutput::kNone) {
    const auto projection =
        output == GdnOutput::kQ8      ? "out_q8"
        : output == GdnOutput::kTiled ? "out_tiled"
        : output == GdnOutput::kHalfPadded &&
                g.half == route::SsmOutF16::kRowGroup4
            ? "out_half4"
        : output == GdnOutput::kHalfPadded || output == GdnOutput::kHalf
            ? "out_half"
            : "out";
    add(projection, std::move(output_rows), {block}, g.out_rows, g.value);
    graph.outputs.push_back(block);
  } else
    graph.outputs.push_back(rows);
  // Fuse the decode alpha GEMM only when the pass, weight and adapter shapes
  // selected it. No later launch can read the discarded alpha buffer.
  constexpr std::string_view pattern[]{"alpha", "recurrence"};
  const Rewrite rewrite{
      pattern, [](std::span<const Launch> part) -> std::optional<Launch> {
        auto fused = part.back();
        fused.kernel = "recurrence_alpha";
        std::erase(fused.reads, part.front().writes.front());
        fused.reads.push_back(part.front().reads.front());
        return fused;
      }};
  // Row-polymorphic layer template. The pass bins above choose the shape rule.
  return BuildPlan(std::move(graph), kernels,
                   recipe.alpha == GdnAlpha::kFused
                       ? std::span(&rewrite, 1)
                       : std::span<const Rewrite>{});
}

class GdnPlanSet : public core::plan::PlanCache<GdnRecipe> {
public:
  GdnPlanSet(const GdnGeometry& geometry,
             const core::plan::KernelTable& kernels)
      : PlanCache(
            kGdnAdaptOutput * 2 - 1,
            [&](unsigned key) { return SelectGdnPlan(geometry, key); },
            [&](GdnRecipe layout) {
              return BuildGdnPlan(geometry, layout, kernels);
            }) {}
};

}  // namespace gufo::models::qwen4exp
