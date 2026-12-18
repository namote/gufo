#pragma once

#include <cmath>
#include <cstddef>
#include <span>
#include <stdexcept>
#include <vector>

#include "src/families/decoder/blocks.hpp"

namespace gufo::families::decoder {

// Coefficients of one wide residual connection (Residual::Wide), computed at
// load from the checkpoint's per-stream logits:
//   read[s]  = sigmoid(read_logit[s])
//   decay[s] = 1 - max_forget * sigmoid(-retention_logit[s])
//   gain[s]  = 2 * sigmoid(write_logit[s])
// One device table per connection, [read | decay | gain]; a reader-only
// connection (the expert shortcut, the final readout) holds read only. The
// kernels take the table as data, so a stream count needs no argument slot.
struct WideCoefficients {
  std::size_t streams{};
  std::vector<float> table;

  static WideCoefficients Reader(std::span<const float> read_logit) {
    return {read_logit.size(), Sigmoids(read_logit)};
  }
  static WideCoefficients Connection(std::span<const float> read_logit,
                                     std::span<const float> write_logit,
                                     std::span<const float> retention_logit,
                                     float max_forget) {
    const auto n = read_logit.size();
    if (!n || write_logit.size() != n || retention_logit.size() != n)
      throw std::invalid_argument("wide residual logits differ in length");
    auto table = Sigmoids(read_logit);
    for (float r : retention_logit)
      table.push_back(
          static_cast<float>(1.0 - double{max_forget} * Sigmoid(-double{r})));
    for (float w : write_logit)
      table.push_back(static_cast<float>(2.0 * Sigmoid(w)));
    return {n, std::move(table)};
  }
  std::span<const float> Read() const { return Part(0); }
  std::span<const float> Decay() const { return Part(1); }
  std::span<const float> Gain() const { return Part(2); }

private:
  static double Sigmoid(double x) { return 1.0 / (1.0 + std::exp(-x)); }
  static std::vector<float> Sigmoids(std::span<const float> logits) {
    if (logits.empty())
      throw std::invalid_argument("wide residual reader has no streams");
    std::vector<float> out;
    for (float x : logits)
      out.push_back(static_cast<float>(Sigmoid(x)));
    return out;
  }
  std::span<const float> Part(std::size_t i) const {
    if ((i + 1) * streams > table.size())
      throw std::out_of_range("wide residual reader has no writer");
    return std::span(table).subspan(i * streams, streams);
  }
};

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
  FullNorm = 4096,
  WideMixer = 8192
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
  const bool half = rows == MoeRows::kHalf && g.half_experts && !ablate &&
                    matrix && (wide || format == CombineNorm::kFloat);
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
          bool(key & InjectPartials) && wide && (half ? prior : defer),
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

  if (layout.settle_residual)
    list.Add("settle_residual", {res, block, prior}, {res});
  if (layout.rows != MoeRows::kBlock &&
      (!layout.fused || layout.norm == CombineNorm::kMixer)) {
    const auto name = layout.rows == MoeRows::kHalf     ? "sum_half"
                      : layout.rows == MoeRows::kVector ? "sum_vector"
                                                        : "sum_exl3";
    list.Add(name, {expert, shared, weights}, {block});
  }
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
  AppendResidual(
      list, {name, Shape::PassRows(), std::move(in), std::move(out)},
      {layout.project ? "ablate" : "", Shape::PassRows(), {block}, {block}});
  if (layout.norm != CombineNorm::kMixer)
    return BuildPlan(std::move(list), kernels);

  // The following mixer owns these outputs. Fuse its combine and, when
  // present, the vector expert sum that produces the combine's block.
  const Buffer norm{"norm.q8", 0, Format::kQ8}, mix{"mixed"},
      q8{"mixed.q8", 0, Format::kQ8};
  list.Add("hc_mix", {norm}, {mix, q8, inject});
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

}  // namespace gufo::families::decoder
