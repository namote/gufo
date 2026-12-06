#pragma once

#include "src/core/adapt/add_term_plan.hpp"

namespace gufo::models::qwen4exp::route {

// The low bits describe the MoE output operand presented to HC.
enum class MoeRows : unsigned { kBlock, kVector, kHalf, kExl3 };
enum CombineKey : unsigned {
  Norm = 4,
  Matrix = 8,
  Prompt = 16,
  FitsNorm = 32,
  Ablate = 64,
  NextMixer = 128,
  DeferResidual = 256,
  HalfResidual = 512,
  PriorResidual = 1024,
  InjectPartials = 2048,
  FullNorm = 4096
};
struct CombineGeometry {
  bool wide, four_lane, half_experts, fixed, tiled_norm, decode_q8;
};
enum class CombineNorm { kFloat, kHalf, kTiled, kWide, kDecode, kMixer };
struct CombineLayout {
  MoeRows rows;
  CombineNorm norm;
  bool fused, project, settle_residual, defer, prior, partials, scale, f32;
  auto operator<=>(const CombineLayout&) const = default;
};

inline CombineLayout SelectCombine(CombineGeometry g, unsigned key) {
  const auto rows = static_cast<MoeRows>(key & 3);
  const bool norm = key & Norm, prefill = key & Prompt, matrix = key & Matrix;
  const bool ablate = key & Ablate, prior = key & HalfResidual;
  const bool wide = norm && matrix && g.wide;
  const bool shared = rows == MoeRows::kExl3 && prefill && g.four_lane &&
                      !ablate && !wide && !prior;
  const bool half =
      rows == MoeRows::kHalf && g.half_experts && !ablate && g.wide && matrix;
  const bool mixer = (rows == MoeRows::kBlock || rows == MoeRows::kVector) &&
                     !ablate && !matrix && norm && (key & NextMixer) &&
                     !prior && !(key & PriorResidual);
  const bool half_norm =
      norm && g.fixed && prefill && (key & FitsNorm) && g.four_lane;
  const auto format =
      wide    ? CombineNorm::kWide
      : mixer ? CombineNorm::kMixer
      : norm && !matrix && !(g.fixed && prefill) && g.decode_q8
          ? CombineNorm::kDecode
      : half_norm ? (g.tiled_norm ? CombineNorm::kTiled : CombineNorm::kHalf)
                  : CombineNorm::kFloat;
  const bool scale =
      (format == CombineNorm::kHalf || format == CombineNorm::kTiled) &&
      !(key & FullNorm);
  const bool defer = (key & DeferResidual) && g.four_lane && !shared && !half &&
                     (wide || scale);
  return {rows,
          format,
          shared || half || (mixer && rows == MoeRows::kVector),
          ablate,
          (prior && !half) || ((key & PriorResidual) && !shared),
          defer,
          bool(key & (HalfResidual | PriorResidual)),
          bool(key & InjectPartials) && norm && (half ? prior : wide && defer),
          scale,
          norm && !scale && !wide};
}

inline auto BuildCombinePlan(CombineLayout layout,
                             const core::plan::KernelTable& kernels) {
  using namespace core::plan;
  const Buffer res{"residual"}, block{"block"}, shared{"shared"},
      weights{"weights"}, inject{"inject.partials"};
  const Buffer expert{
      "expert_rows", 0,
      layout.rows == MoeRows::kHalf ? Format::kF16 : Format::kF32};
  const Buffer prior{"residual.weights"}, scale{"norm.scale"};
  LaunchList list{{res, inject}, {res}, {}};
  if (layout.prior)
    list.inputs.insert(list.inputs.end(), {prior, block});
  if (layout.rows == MoeRows::kBlock)
    list.inputs.push_back(block);
  else
    list.inputs.insert(list.inputs.end(), {weights, shared, expert});
  auto add = [&](std::string_view name, std::vector<Buffer> in,
                 std::vector<Buffer> out) {
    list.launches.push_back(
        {name, Shape::PassRows(), std::move(in), std::move(out)});
  };
  if (layout.settle_residual)
    add("settle_residual", {res, block, prior}, {res});
  if (layout.rows != MoeRows::kBlock &&
      (!layout.fused || layout.norm == CombineNorm::kMixer)) {
    const auto name = layout.rows == MoeRows::kHalf     ? "sum_half"
                      : layout.rows == MoeRows::kVector ? "sum_vector"
                                                        : "sum_exl3";
    add(name, {expert, shared, weights}, {block});
  }
  if (layout.project)
    adapt::AppendAddTerm(list, adapt::AddTerm::kAbliteration,
                         {"ablate", Shape::PassRows(), {block}, {block}});
  const std::string_view name = layout.fused && layout.rows == MoeRows::kHalf
                                    ? "hc_moe_half"
                                : layout.norm == CombineNorm::kMixer ? "hc_q8"
                                : layout.norm == CombineNorm::kWide  ? "hc_wide"
                                : layout.norm == CombineNorm::kDecode ? "hc_q8"
                                                                      : "hc";
  std::vector<Buffer> in{res, inject};
  if (layout.prior && !layout.settle_residual)
    in.insert(in.end(), {block, prior});
  if (layout.fused && layout.norm != CombineNorm::kMixer)
    in.insert(in.end(), {expert, shared, weights});
  else
    in.push_back(block);
  std::vector<Buffer> out{layout.defer ? prior : res};
  if (layout.norm == CombineNorm::kTiled || layout.norm == CombineNorm::kWide)
    out.push_back({"norm.tiles", 0, Format::kQ8});
  if (layout.norm == CombineNorm::kHalf || layout.norm == CombineNorm::kWide)
    out.push_back({"norm.half", 0, Format::kF16});
  if (layout.norm == CombineNorm::kDecode || layout.norm == CombineNorm::kMixer)
    out.push_back({"norm.q8", 0, Format::kQ8});
  if (layout.scale)
    out.push_back(scale);
  if (layout.f32)
    out.push_back({"norm.f32"});
  if (layout.partials)
    out.push_back(inject);
  list.outputs = out;
  if (layout.defer)
    list.outputs.push_back(block);
  add(name, std::move(in), std::move(out));
  if (layout.norm != CombineNorm::kMixer)
    return BuildPlan(std::move(list), kernels);

  // The following mixer owns these outputs. Fuse its combine and, when
  // present, the vector expert sum that produces the combine's block.
  const Buffer norm{"norm.q8", 0, Format::kQ8}, mix{"mixed"},
      q8{"mixed.q8", 0, Format::kQ8};
  add("hc_mix", {norm}, {mix, q8, inject});
  list.outputs = {res, mix, q8, inject};
  constexpr std::string_view block_mix[]{"hc_q8", "hc_mix"};
  constexpr std::string_view expert_mix[]{"sum_vector", "hc_q8", "hc_mix"};
  const Rewrite rule{
      layout.fused ? std::span<const std::string_view>(expert_mix)
                   : std::span<const std::string_view>(block_mix),
      [](std::span<const Launch> ops) -> std::optional<Launch> {
        Launch fused = ops.front();
        fused.kernel = "next_mixer";
        if (ops.size() == 3) {
          const auto& combine = ops[1].reads;
          for (const auto& slot : combine)
            if (slot != ops.front().writes.front())
              fused.reads.push_back(slot);
        }
        fused.writes = ops.back().writes;
        fused.writes.push_back(ops[ops.size() - 2].writes.front());
        return fused;
      }};
  return BuildPlan(std::move(list), kernels, {&rule, 1});
}

}  // namespace gufo::models::qwen4exp::route
