// MoE projection, expert dispatch and reduction families.
#include "src/models/qwen4exp/kernels/rocm/router_shape.hpp"
#include "src/models/qwen4exp/runtime/executor_internal.hpp"
#include "src/models/qwen4exp/runtime/moe_plan.hpp"

namespace gufo::models::qwen4exp::rocm {
namespace {
using route::MoeFeatures;
using route::MoeLayout;
using RawExpert = decltype(&qfn_mmq_q4_K_moe_raw);

RawExpert RawProjection(GgmlType type) {
  switch (type) {
    case GgmlType::kQ4_K:
      return qfn_mmq_q4_K_moe_raw;
    case GgmlType::kQ5_K:
      return qfn_mmq_q5_K_moe_raw;
    case GgmlType::kQ5_1:
      return qfn_mmq_q5_1_moe_raw;
    case GgmlType::kQ8_0:
      return qfn_mmq_q8_0_moe_raw;
    default:
      return nullptr;
  }
}
struct ExpertProjection {
  int type;
  RawExpert tiled;
};
}  // namespace

bool Executor::WmmaExpertShape(const DeviceLayer& l, const Config& c) {
  return (l.ffn_gate_exps.type == GgmlType::kQ4_K ||
          l.ffn_gate_exps.type == GgmlType::kQ5_K) &&
         l.ffn_gate_exps.type == l.ffn_up_exps.type &&
         route::RoutedWmmaDown(l.ffn_down_exps.type) !=
             route::RoutedDown::kNone &&
         c.hidden_size % 256 == 0 && c.expert_ff % 64 == 0;
}

struct Executor::MoePrograms {
  using Cache = core::plan::PlanCache<MoeLayout>;
  struct Layer {
    const Cache* cache{};
    std::array<TermWeight, 2> gates;
    TermWeight down_terms, shared_terms;
    std::vector<core::plan::BoundLaunch> exl3_chunk;
    bool wmma{}, exl3{}, defer_wmma{}, half_mix{};
    ExpertProjection raw_gate{}, raw_up{}, raw_down{};
    RouterFusedLaunch router{};
    WeightType gate{}, down{};
  };
  std::map<MoeFeatures, Cache> shapes;
  std::vector<Layer> layers;
};

struct Executor::MoeRun {
  const Executor& e;
  const DeviceLayer& l;
  const MoePrograms::Layer& layer;
  const float* x;
  float* out;
  unsigned rows;
  std::string* error;
  ConvertedRows converted;
  const std::uint16_t* rotated{};
  MoeOutput* produced{};
  const MoeLayout* layout{};
  const Config& c = e.config();
  const Scratch& s = e.s_;
  // The routed kernels own the routed_input/tiles banks. The shared MLP
  // owns these projection, slice and rotated-input slots even on a side lane.
  const Exl3Scratch shared_decode{
      .projection = e.exl3_.projection,
      .slice = e.exl3_.slice,
      .slice_elements = e.exl3_.slice_elements,
      .rotated_input = e.exl3_.rotated_input,
      .rotated_input_elements = e.exl3_.rotated_input_elements};
  const unsigned used = c.num_experts_used;
  unsigned slots = rows * used;
  std::uint32_t max_rows{}, tiles{}, tile_rows{};
  int tile_cols{};
  std::optional<Scratch> original;
  std::optional<LoraRowScope> tail_scope;
  std::optional<PrefillPhase> tail_phase;
  ~MoeRun() {
    if (original)
      e.UseScratch(*original);
  }
  bool check(bool ok, const char* message) const {
    if (!ok)
      AssignError(error, message);
    return ok;
  }
  bool router() {
    return e.Dense({e.stream_, e.exl3_, nullptr, converted}, l.router, x,
                   s.router, rows, error);
  }
  bool fused_router() {
    layer.router(l.router.data, x, s.router, rows, l.router.rows, l.router.cols,
                 s.ids, s.weights, c.num_experts, used, e.router_fused_state_,
                 e.stream_);
    return true;
  }
  bool topk() {
    RouterTopK(s.router, c.num_experts + 1, s.ids, s.weights, rows,
               c.num_experts, used, e.stream_);
    return true;
  }
  bool topk_tiles() {
    RouterTopKTiles(s.router, c.num_experts + 1, s.ids, s.weights, rows,
                    c.num_experts, used, e.exl3_.tiles, e.exl3_.tile_count,
                    e.exl3_.route_arrivals, Exl3RouteTileRows(rows), e.stream_);
    return true;
  }
  bool counts() {
    ExpertCounts(s.ids, s.expert_counts, rows, c.num_experts, used, e.stream_);
    return Check(hipMemcpyAsync(e.counts_host_, s.expert_counts,
                                c.num_experts * sizeof(std::uint32_t),
                                hipMemcpyDeviceToHost, e.stream_),
                 "expert counts download", error) &&
           Check(hipEventRecord(e.counts_ready_, e.stream_),
                 "expert counts event", error);
  }
  hipStream_t stream(const core::plan::BoundLaunch& op) const {
    return op.lane == core::plan::Lane::kSide ? e.side_stream_ : e.stream_;
  }
  bool shared_prefill(const core::plan::BoundLaunch& op) {
    const auto h = stream(op);
    if (!e.Exl3DensePrefill({&l.shexp_gate, &l.shexp_up},
                            {s.shexp_up, s.shexp_gate}, x, rows, error,
                            &e.exl3_shared_workspace_, h))
      return false;
    Swiglu(s.shexp_up, s.shexp_gate, std::size_t{rows} * l.shexp_gate.rows, h);
    if (!e.Exl3DensePrefill({&l.shexp_down}, {s.shexp_out}, s.shexp_up, rows,
                            error, &e.exl3_shared_workspace_, h))
      return false;
    if (e.diagnostics_active_)
      ++e.cycle_diagnostics_.prefill_shared_overlaps;
    return true;
  }
  bool shared_fast(const core::plan::BoundLaunch& op) {
    return check(Exl3SharedMlp(l, x, s.shexp_gate, s.shexp_up, s.shexp_out,
                               rows, shared_decode, stream(op), rotated),
                 "shared EXL3 MLP launch failed");
  }
  bool shared_gate(const core::plan::BoundLaunch& op) {
    return e.GatedDense({stream(op), shared_decode, nullptr, converted},
                        l.shexp_up, l.shexp_gate, x, s.shexp_up, rows,
                        layout->stage_gate ? &l.shexp_down : nullptr, error,
                        layout->fused_gate) != GatedRows::kFailed;
  }
  template<bool Narrow>
  bool shared_half(const core::plan::BoundLaunch& op) {
    const auto h = stream(op);
    if constexpr (Narrow)
      NarrowActivations(s.shexp_up, s.shexp_half, false,
                        std::size_t{rows} * l.shexp_down.cols, h);
    return check(DenseF16Gemm(l.shexp_down.data, s.shexp_half, s.shexp_out,
                              rows, l.shexp_down.rows, l.shexp_down.cols, h),
                 "shared expert F16 GEMM failed");
  }
  bool shared_down_terms(const core::plan::BoundLaunch& op) {
    return e.ProjectionTerms(stream(op), {&layer.shared_terms, 1},
                             {s.shexp_out}, s.shexp_up, rows, error);
  }
  template<bool Tiled>
  bool shared_down(const core::plan::BoundLaunch& op) {
    ConvertedRows input{};
    if constexpr (Tiled)
      input.tiled = s.x_q8t;
    return e.Dense({stream(op), shared_decode, nullptr, input}, l.shexp_down,
                   s.shexp_up, s.shexp_out, rows, error);
  }
  bool final_row() {
    original.emplace(s);
    e.UseScratch(e.RowScratch(*original, rows - 1));
    tail_scope.emplace(e, rows - 1);
    tail_phase.emplace(true);
    x += std::size_t{rows - 1} * c.hidden_size;
    out += std::size_t{rows - 1} * c.hidden_size;
    rows = 1;
    slots = used;
    return true;
  }
  template<bool Wide>
  bool tile_map() {
    if (!Check(hipEventSynchronize(e.counts_ready_), "expert counts", error))
      return false;
    tile_rows = Wide ? 128 : RoutedTileRows(slots, c);
    max_rows = 1;
    for (unsigned i = 0; i < c.num_experts; ++i) {
      max_rows = std::max(max_rows, e.counts_host_[i]);
      for (unsigned j = 0; j < (e.counts_host_[i] + tile_rows - 1) / tile_rows;
           ++j)
        e.tiles_host_[tiles++] = static_cast<int>(i | (j << 16));
    }
    tile_cols = qfn_mmq_routed_tile_cols_for_counts(
        e.counts_host_, static_cast<int>(c.num_experts));
    return !tiles || Check(hipMemcpyAsync(s.routed_tiles, e.tiles_host_,
                                          tiles * sizeof(int),
                                          hipMemcpyHostToDevice, e.stream_),
                           "routed tile map upload", error);
  }
  void set_hints(const DeviceTensor& w) const {
    qfn_mmq_set_routed_max_expert_rows(
        static_cast<int>(max_rows ? max_rows : rows));
    qfn_mmq_set_routed_tile_cols(
        max_rows ? tile_cols : RoutedTileCols(rows, used, w.experts));
  }
  template<bool Preq>
  bool gated_vec() {
    const auto& w = l.ffn_gate_exps;
    if constexpr (Preq)
      return check(!qfn_mmq_moe_gated_vec_preq(
                       layer.raw_gate.type, w.data, l.ffn_up_exps.data,
                       converted.q8, s.ids, s.gate_e, w.rows, w.cols, rows,
                       w.experts, used, e.stream_),
                   "gated expert vector projection failed");
    return check(
        !qfn_mmq_moe_gated_vec(layer.raw_gate.type, w.data, l.ffn_up_exps.data,
                               x, s.ids, s.gate_e, w.rows, w.cols, rows,
                               w.experts, used, e.stream_),
        "gated expert vector projection failed");
  }
  bool pair_vec() {
    const auto& w = l.ffn_gate_exps;
    return check(!qfn_mmq_moe_vec(layer.raw_gate.type, w.data, x, s.ids,
                                  s.gate_e, w.rows, w.cols, rows, w.experts,
                                  used, e.stream_, l.ffn_up_exps.data, s.up_e),
                 "expert vector pair GEMM failed");
  }
  bool pair_q4() {
    const auto& w = l.ffn_gate_exps;
    set_hints(w);
    return check(!qfn_mmq_q4_K_moe_pair_unique(
                     w.data, l.ffn_up_exps.data, x, s.ids, s.gate_e, s.up_e,
                     w.rows, w.cols, rows, w.experts, used, e.stream_),
                 "expert pair GEMM failed");
  }
  template<auto Weight, auto Output, auto Raw, bool Tiled, bool Down = false>
  bool project() {
    const auto& w = l.*Weight;
    auto* y = s.*Output;
    const auto* input = Down ? s.gate_e : x;
    const auto n = Down ? slots : rows, top = Down ? 1U : used;
    int rc;
    if constexpr (Tiled) {
      set_hints(w);
      auto launch = (layer.*Raw).tiled;
      rc = launch ? launch(w.data, input, s.ids, y, w.rows, w.cols, n,
                           w.experts, top, e.stream_)
                  : -1;
    } else
      rc = qfn_mmq_moe_vec((layer.*Raw).type, w.data, input, s.ids, y, w.rows,
                           w.cols, n, w.experts, top, e.stream_);
    return check(!rc, "expert GEMM failed");
  }
  bool routed_down_terms() {
    return e.ExpertTerms(layer.down_terms, s.gate_e, s.down_e, slots, s.ids, 1,
                         used, error);
  }
  bool routed_gate_terms() {
    return e.ProjectionTerms(e.stream_, layer.gates, {s.gate_e, s.up_e}, x,
                             slots, error, {s.ids, used}, used);
  }
  bool expert_swiglu() {
    Swiglu(s.gate_e, s.up_e, std::size_t{slots} * c.expert_ff, e.stream_);
    return true;
  }
  bool compact() {
    RoutedCompact(s.ids, s.expert_counts, s.routed_bounds, s.routed_cursors,
                  s.rows_token, s.rows_slot, rows, used, c.num_experts,
                  e.stream_);
    return true;
  }
  bool half_input() {
    e.PrepareHalfInput(e.stream_, x, rows, c.hidden_size);
    converted.half = static_cast<const __half*>(s.x_half);
    return true;
  }
  template<bool Wide>
  bool wmma_gate() {
    auto* up = reinterpret_cast<__half*>(s.up_e);
    if constexpr (Wide)
      return check(
          RoutedGatedF16Gemm(l.ffn_gate_exps.data, l.ffn_up_exps.data,
                             layer.gate, converted.half, s.routed_tiles, tiles,
                             s.routed_bounds, s.rows_token, s.rows_slot, up,
                             c.expert_ff, c.hidden_size, e.stream_),
          "routed F16 gate/up GEMM failed");
    return check(
        RoutedF16Gemm(l.ffn_gate_exps.data, layer.gate, converted.half,
                      s.routed_tiles, tiles, tile_rows, s.routed_bounds,
                      s.rows_token, s.rows_slot, nullptr, s.gate_e, nullptr,
                      c.expert_ff, c.hidden_size, e.stream_) &&
            RoutedF16Gemm(l.ffn_up_exps.data, layer.gate, converted.half,
                          s.routed_tiles, tiles, tile_rows, s.routed_bounds,
                          s.rows_token, s.rows_slot, s.gate_e, nullptr, up,
                          c.expert_ff, c.hidden_size, e.stream_),
        "routed F16 gate/up GEMM failed");
  }
  template<bool WideQ5>
  bool wmma_down() {
    const auto* act = reinterpret_cast<const __half*>(s.up_e);
    auto* down = reinterpret_cast<__half*>(s.down_e);
    if constexpr (WideQ5)
      return check(qwen4::RoutedDownQ5KF16Gemm(
                       l.ffn_down_exps.data, act, s.routed_tiles, tiles,
                       s.routed_bounds, s.rows_slot, s.rows_slot, down,
                       c.hidden_size, c.expert_ff, e.stream_),
                   "routed F16 down GEMM failed");
    return check(
        RoutedF16Gemm(l.ffn_down_exps.data, layer.down, act, s.routed_tiles,
                      tiles, tile_rows, s.routed_bounds, s.rows_slot,
                      s.rows_slot, nullptr, nullptr, down, c.hidden_size,
                      c.expert_ff, e.stream_),
        "routed F16 down GEMM failed");
  }
  bool adapted_wmma_gate() {
    // The up dots occupy the not-yet-written down rows (expert_ff <= hidden).
    const auto project = [&](const DeviceTensor& w, float* dst) {
      return RoutedF16Gemm(w.data, layer.gate, converted.half, s.routed_tiles,
                           tiles, tile_rows, s.routed_bounds, s.rows_token,
                           s.rows_slot, nullptr, dst, nullptr, c.expert_ff,
                           c.hidden_size, e.stream_);
    };
    return check(
        project(l.ffn_gate_exps, s.gate_e) && project(l.ffn_up_exps, s.down_e),
        "routed F16 gate/up GEMM failed");
  }
  bool half_gate_terms() {
    const auto term = [&](const TermWeight& w, float* dst) {
      return e.ExpertTerms(
          w, {nullptr, converted.half}, {dst, 0, 0, nullptr, 0}, slots,
          {s.ids, used, s.rows_slot, s.routed_bounds + c.num_experts, 0}, used,
          error, RoutedCompactRows(slots, c.num_experts));
    };
    return term(layer.gates[0], s.gate_e) && term(layer.gates[1], s.down_e);
  }
  bool adapted_wmma_down() {
    auto* act = reinterpret_cast<__half*>(s.up_e);
    SwigluHalf(s.gate_e, s.down_e, act, std::size_t{slots} * c.expert_ff,
               e.stream_);
    return check(
        RoutedF16Gemm(l.ffn_down_exps.data, layer.down, act, s.routed_tiles,
                      tiles, tile_rows, s.routed_bounds, s.rows_slot,
                      s.rows_slot, nullptr, nullptr,
                      reinterpret_cast<__half*>(s.down_e), c.hidden_size,
                      c.expert_ff, e.stream_),
        "routed F16 down GEMM failed");
  }
  bool half_down_terms() {
    return e.ExpertTerms(
        layer.down_terms, {nullptr, reinterpret_cast<__half*>(s.up_e)},
        {nullptr, 0, 0, nullptr, 0, reinterpret_cast<__half*>(s.down_e)}, slots,
        {s.ids, 1, s.rows_slot, s.routed_bounds + c.num_experts, 0}, used,
        error, RoutedCompactRows(slots, c.num_experts));
  }

  bool exl3_decode() {
    for (std::uint32_t first = 0; first < rows; first += 64) {
      const auto count = std::min(64U, rows - first);
      const auto assignment = std::size_t{first} * c.num_experts_used;
      // Raw down dots: Exl3RoutedCombine restores them in the epilogue.
      Exl3RoutedMlp(
          l, x + std::size_t{first} * c.hidden_size, s.ids + assignment,
          s.gate_e, s.up_e, s.down_e + assignment * c.hidden_size, count,
          c.num_experts_used, e.exl3_, e.stream_, nullptr, layout->tiles, true);
      if (e.diagnostics_active_) {
        if (e.exl3_.down_exponents != nullptr)
          e.cycle_diagnostics_.scaled_down_rows +=
              std::uint64_t{count} * c.num_experts_used;
        if (!e.DiagnosticCount(e.exl3_.tile_count,
                               &e.cycle_diagnostics_.expert_tile_reads, error))
          return false;
      }
    }
    return true;
  }
  bool exl3_prefill() {
    // Keep this route for EVERY kPrefill row, including singleton tails.
    // Selecting decode GEMV by token/bucket width changes the reduction
    // tree when a Sync/checkpoint boundary moves. X3 is a phase contract,
    // not a minimum-row heuristic; its 64-row tile never changes here.
    const auto scratch = e.Exl3PrefillView();
    // Raw down dots stay packed; the combine below restores and sums them.
    Exl3PrefillExpertsRaw(l, x, s.ids, rows, c.num_experts_used,
                          kExl3PrefillTileRows, scratch, e.stream_);
    if (e.diagnostics_active_) {
      e.cycle_diagnostics_.prefill_expert_rows += rows;
      e.cycle_diagnostics_.expert_tile_reads_complete = false;
      if (!e.DiagnosticCount(e.exl3_prefill_.bucket_count,
                             &e.cycle_diagnostics_.prefill_expert_buckets,
                             error))
        return false;
    }
    return true;
  }
  struct Chunk {
    MoeRun& r;
    const float* x;
    const std::int32_t* ids;
    float* down;
    unsigned n;
    bool gate() {
      Exl3RoutedGate(r.l, x, ids, r.s.gate_e, r.s.up_e, n, r.used, r.e.exl3_,
                     r.e.stream_, nullptr, r.layout->tiles);
      return true;
    }
    bool gate_terms() {
      return r.e.ProjectionTerms(r.e.stream_, r.layer.gates,
                                 {r.s.gate_e, r.s.up_e}, x, n * r.used, r.error,
                                 {ids, r.used}, r.used);
    }
    bool project() {
      Exl3RoutedDown(r.l, ids, r.s.gate_e, r.s.up_e, down, n, r.used, r.e.exl3_,
                     r.e.stream_, nullptr, true);
      return true;
    }
    bool down_terms() {
      return r.e.ExpertTerms(r.layer.down_terms, r.s.gate_e, down, n * r.used,
                             ids, 1, r.used, r.error);
    }
    static auto Plan(const MoeFeatures& f) {
      using namespace core::plan;
      const Buffer x{"mix"}, ids{"ids", 0, Format::kI32}, gate{"gate"},
          up{"up"}, act{"activation"}, out{"down"};
      LaunchList list{
          {x, ids}, {out}, {{"gate", Shape::PassRows(), {x, ids}, {gate, up}}}};
      if (f.gate_terms)
        adapt::AppendAddTerm(
            list, adapt::AddTerm::kLora,
            {"gate_terms", Shape::PassRows(), {x, ids, gate, up}, {gate, up}});
      list.launches.push_back(
          {"down", Shape::PassRows(), {ids, gate, up}, {act, out}});
      if (f.down_terms)
        adapt::AppendAddTerm(
            list, adapt::AddTerm::kLora,
            {"down_terms", Shape::PassRows(), {act, ids, out}, {out}});
      return BuildPlan(
          std::move(list),
          {{"gate", FamilyKernel<Chunk, &Chunk::gate>},
           {"gate_terms", FamilyKernel<Chunk, &Chunk::gate_terms>},
           {"down", FamilyKernel<Chunk, &Chunk::project>},
           {"down_terms", FamilyKernel<Chunk, &Chunk::down_terms>}});
    }
  };
  bool exl3_adapted() {
    for (unsigned first = 0; first < rows; first += 64) {
      const auto offset = std::size_t{first} * used;
      const LoraRowScope scope(e, first);
      Chunk chunk{*this, x + std::size_t{first} * c.hidden_size, s.ids + offset,
                  s.down_e + offset * c.hidden_size,
                  std::min(64U, rows - first)};
      if (!e.RunLayerPlan(layer.exl3_chunk, &chunk, error))
        return false;
    }
    return true;
  }
  template<auto Epilogue>
  bool epilogue() {
    Epilogue(s.down_e, s.weights, s.shexp_out, s.router + c.num_experts,
             c.num_experts + 1, out, rows, used, c.hidden_size, e.stream_);
    return true;
  }
  bool epilogue_half() {
    MoeEpilogueVec4F16(reinterpret_cast<const __half*>(s.down_e), s.weights,
                       s.shexp_out, s.router + c.num_experts, c.num_experts + 1,
                       out, rows, used, c.hidden_size, e.stream_);
    return true;
  }
  bool settle() {
    e.ApplyPendingResidual();
    return true;
  }
  bool exl3_combine() {
    Exl3RoutedCombine(l, s.ids, rows, used, s.down_e, s.weights, s.shexp_out,
                      s.router + c.num_experts, c.num_experts + 1, out,
                      e.stream_);
    return true;
  }
  bool exl3_prefill_combine() {
    Exl3PrefillCombine(l, e.Exl3PrefillView(), s.ids, rows, used, s.weights,
                       s.shexp_out, s.router + c.num_experts, c.num_experts + 1,
                       out, e.stream_);
    return true;
  }
  template<MoeOutput::Kind Kind>
  bool publish() {
    *produced = {Kind, &l};
    return true;
  }
  static core::plan::KernelTable Kernels() {
    using R = MoeRun;
    using L = MoePrograms::Layer;
    using core::plan::FamilyKernel;
    return {
        {"router", FamilyKernel<R, &R::router>},
        {"fused_router", FamilyKernel<R, &R::fused_router>},
        {"topk", FamilyKernel<R, &R::topk>},
        {"topk_tiles", FamilyKernel<R, &R::topk_tiles>},
        {"shared_fast", FamilyKernel<R, &R::shared_fast>},
        {"shared_prefill", FamilyKernel<R, &R::shared_prefill>},
        {"shared_gate", FamilyKernel<R, &R::shared_gate>},
        {"shared_down", FamilyKernel<R, &R::shared_down<false>>},
        {"shared_half", FamilyKernel<R, &R::shared_half<false>>},
        {"shared_tiled", FamilyKernel<R, &R::shared_down<true>>},
        {"shared_narrow_half", FamilyKernel<R, &R::shared_half<true>>},
        {"expert_counts", FamilyKernel<R, &R::counts>},
        {"final_row", FamilyKernel<R, &R::final_row>},
        {"tile_map", FamilyKernel<R, &R::tile_map<false>>},
        {"wide_map", FamilyKernel<R, &R::tile_map<true>>},
        {"gated_vec", FamilyKernel<R, &R::gated_vec<false>>},
        {"gated_preq", FamilyKernel<R, &R::gated_vec<true>>},
        {"pair_vec", FamilyKernel<R, &R::pair_vec>},
        {"pair_q4", FamilyKernel<R, &R::pair_q4>},
        {"expert_swiglu", FamilyKernel<R, &R::expert_swiglu>},
        {"compact", FamilyKernel<R, &R::compact>},
        {"half_input", FamilyKernel<R, &R::half_input>},
        {"wmma_gate", FamilyKernel<R, &R::wmma_gate<false>>},
        {"wide_gate", FamilyKernel<R, &R::wmma_gate<true>>},
        {"wmma_down", FamilyKernel<R, &R::wmma_down<false>>},
        {"wide_down_q5", FamilyKernel<R, &R::wmma_down<true>>},
        {"adapted_wmma_gate", FamilyKernel<R, &R::adapted_wmma_gate>},
        {"half_gate_terms", FamilyKernel<R, &R::half_gate_terms>},
        {"adapted_wmma_down", FamilyKernel<R, &R::adapted_wmma_down>},
        {"half_down_terms", FamilyKernel<R, &R::half_down_terms>},
        {"routed_gate_terms", FamilyKernel<R, &R::routed_gate_terms>},
        {"routed_down_terms", FamilyKernel<R, &R::routed_down_terms>},
        {"shared_down_terms", FamilyKernel<R, &R::shared_down_terms>},
        {"exl3_decode", FamilyKernel<R, &R::exl3_decode>},
        {"exl3_prefill", FamilyKernel<R, &R::exl3_prefill>},
        {"exl3_adapted", FamilyKernel<R, &R::exl3_adapted>},
        {"epilogue_vec", FamilyKernel<R, &R::epilogue<MoeEpilogue>>},
        {"epilogue_vec4", FamilyKernel<R, &R::epilogue<MoeEpilogueVec4>>},
        {"epilogue_half", FamilyKernel<R, &R::epilogue_half>},
        {"exl3_combine", FamilyKernel<R, &R::exl3_combine>},
        {"exl3_prefill_combine", FamilyKernel<R, &R::exl3_prefill_combine>},
        {"return_vec", FamilyKernel<R, &R::publish<MoeOutput::kVector>>},
        {"return_half", FamilyKernel<R, &R::publish<MoeOutput::kHalf>>},
        {"return_exl3", FamilyKernel<R, &R::publish<MoeOutput::kExl3>>},
        {"settle", FamilyKernel<R, &R::settle>},
        {"gate_raw",
         FamilyKernel<R,
                      &R::project<&DeviceLayer::ffn_gate_exps, &Scratch::gate_e,
                                  &L::raw_gate, true, false>>},
        {"gate_vec",
         FamilyKernel<R,
                      &R::project<&DeviceLayer::ffn_gate_exps, &Scratch::gate_e,
                                  &L::raw_gate, false, false>>},
        {"up_raw",
         FamilyKernel<R, &R::project<&DeviceLayer::ffn_up_exps, &Scratch::up_e,
                                     &L::raw_up, true, false>>},
        {"up_vec",
         FamilyKernel<R, &R::project<&DeviceLayer::ffn_up_exps, &Scratch::up_e,
                                     &L::raw_up, false, false>>},
        {"down_raw",
         FamilyKernel<R,
                      &R::project<&DeviceLayer::ffn_down_exps, &Scratch::down_e,
                                  &L::raw_down, true, true>>},
        {"down_vec",
         FamilyKernel<R,
                      &R::project<&DeviceLayer::ffn_down_exps, &Scratch::down_e,
                                  &L::raw_down, false, true>>},
    };
  }
  bool execute(unsigned mode) {
    using namespace route;
    const unsigned key =
        mode | (prefill_phase ? PrefillMoe : 0U) |
        (rows > kVecBatch ? WideRows : 0U) |
        (ExpertMatrixRows(rows) ? MatrixExperts : 0U) |
        ((prefill_phase || slots > 4 * kVecBatch) && MatrixRows(rows)
             ? MatrixSlots
             : 0U) |
        (rows <= e.scratch_rows_ ? FitsMoe : 0U) |
        (rows >= 512 && rows <= e.scratch_rows_ &&
                 e.exl3_shared_workspace_.input
             ? EarlyShared
             : 0U) |
        (e.stream_ != e.side_stream_ &&
                 (reinterpret_cast<std::uintptr_t>(x) % 16) == 0
             ? FuseRouter
             : 0U) |
        (rows <= 64 && slots <= kExl3FusedTileAssignments ? TilesReady : 0U) |
        (e.decode_overlap_ ? DecodeOverlap : 0U) |
        (out == s.block_out ? BlockOutput : 0U) |
        (converted.q8 ? InputQ8 : 0U) | (converted.half ? InputHalf : 0U);
    const auto& program = (*layer.cache)[key];
    layout = &program.layout;
    try {
      return e.RunLayerPlan(program.launches, this, error);
    } catch (const std::exception& ex) {
      AssignError(error, ex.what());
      return false;
    }
  }
};

Executor::FfnRoutes Executor::FfnRoutesFor(const DeviceLayer& l, unsigned rows,
                                           const DeviceMixer* next) const {
  const auto& layer = lora_pass_.plans->moe->layers[LayerIndex(l)];
  const bool defer = layer.defer_wmma && ExpertMatrixRows(rows);
  const bool half =
      defer && layer.half_mix && prefill_phase && rows <= scratch_rows_;
  return {defer, half, layer.exl3,
          layer.exl3 ? prefill_phase : next && FusedMixer(*next, rows)};
}

void Executor::PrepareMoePlans() {
  using namespace route;
  auto programs = std::make_shared<MoePrograms>();
  const auto kernels = MoeRun::Kernels();
  const auto& c = config();
  const auto prepare = [&](const DeviceLayer& l) {
    const auto& a = l.ffn_gate_exps;
    const auto& b = l.ffn_up_exps;
    const auto& d = l.ffn_down_exps;
    const auto& sd = l.shexp_down;
    const auto roles = ResidentTerms(l);
    MoePrograms::Layer layer;
    layer.gates = {BindTermWeight(a), BindTermWeight(b)};
    layer.down_terms = BindTermWeight(d);
    layer.shared_terms = BindTermWeight(sd);
    layer.wmma = WmmaExpertShape(l, c);
    const auto projection = [](GgmlType t) {
      return ExpertProjection{static_cast<int>(t), RawProjection(t)};
    };
    layer.raw_gate = projection(a.type);
    layer.raw_up = projection(b.type);
    layer.raw_down = projection(d.type);
    layer.gate =
        a.type == GgmlType::kQ5_K ? WeightType::kQ5_K : WeightType::kQ4_K;
    layer.down = d.type == GgmlType::kQ8_0   ? WeightType::kQ8_0
                 : d.type == GgmlType::kQ5_K ? WeightType::kQ5_K
                                             : WeightType::kQ5_1;
    const bool plain = !l.router.exl3 && (l.router.type == GgmlType::kF32 ||
                                          l.router.type == GgmlType::kF16 ||
                                          l.router.type == GgmlType::kBF16);
    if (plain)
      layer.router = ResolveFusedRouter(SmallType(l.router.type));
    const auto full = [](const DeviceTensor& w) {
      return w.exl3 && w.experts == 1 && !w.output_begin &&
             w.rows == w.exl3->n && w.cols == w.exl3->k;
    };
    const bool full_shared = full(l.shexp_gate) && full(l.shexp_up) && full(sd);
    const bool same = a.type == b.type && a.rows == b.rows &&
                      a.cols == b.cols && a.experts == b.experts;
    const auto& p = exl3_.projection;
    const gufo::hip::Exl3FastWorkspace ws{
        p.fast_input,      p.fast_input_elements,
        p.fast_counters,   p.fast_counter_count,
        p.fast_down_input, p.fast_down_input_elements};
    const gufo::hip::Exl3FastMlp mlp{
        l.shexp_gate.exl3, l.shexp_up.exl3, sd.exl3, s_.shexp_gate,
        s_.shexp_up,       s_.shexp_out,    sd.rows};
    const MoeFeatures f{
        .exl3 = a.exl3 != nullptr,
        .tile_router = a.exl3 && exl3_.route_arrivals,
        .fused_router =
            plain && !(roles & RoleBit(R::kRouter)) &&
            format_.fused_decode_kernels &&
            l.router.rows == c.num_experts + 1 &&
            RouterFusedShape(l.router.data, s_.mixed, 1, l.router.rows,
                             l.router.cols, c.num_experts, c.num_experts_used,
                             router_fused_state_),
        .half_router = !format_.stable_projections && !l.router.exl3 &&
                       l.router.type == GgmlType::kF16 &&
                       l.router.cols == c.hidden_size,
        .shared_exl3 = full_shared && SideBranchAvailable(),
        .shared_fast = l.shexp_gate.exl3 && l.shexp_up.exl3 && sd.exl3 &&
                       gufo::hip::Exl3FastMlpSupported(mlp, ws),
        .shared_prefill = full_shared,
        .group_gate = l.shexp_gate.exl3 && l.shexp_up.exl3 &&
                      l.shexp_gate.cols == l.shexp_up.cols,
        .can_fork = side_stream_ && side_start_ && side_done_,
        .shared_q8 = l.shexp_gate.type == GgmlType::kQ8_0 &&
                     l.shexp_up.type == GgmlType::kQ8_0 &&
                     sd.type == GgmlType::kQ8_0,
        .down_half = sd.type == GgmlType::kQ8_0 &&
                     DenseF16Shape(sd.rows, sd.cols) &&
                     sd.cols <= model_->max_half_cols(),
        .down_tiled = sd.type == GgmlType::kQ8_0 && sd.cols % 32 == 0,
        .stage_down = sd.cols == l.shexp_up.rows,
        .trim_final = a.type == GgmlType::kQ8_0 && b.type == GgmlType::kQ8_0 &&
                      d.type == GgmlType::kQ8_0,
        .pair = same,
        .pair_q4 = same && a.type == GgmlType::kQ4_K,
        .gated_vector =
            same && c.num_experts_used <= 32 &&
            (a.type == GgmlType::kQ4_K || a.type == GgmlType::kQ5_K ||
             a.type == GgmlType::kQ8_0),
        .wmma = layer.wmma,
        .wmma_adapted = c.expert_ff <= c.hidden_size,
        .wide_down_q5 = RoutedWmmaDown(d.type) == RoutedDown::kQ5K,
        .defer_vec = c.num_experts_used <= kFusedMoeEpilogueSlots,
        .shared_gate_terms = bool(roles & kSharedGateTerms),
        .shared_down_terms = bool(roles & RoleBit(R::kSharedDown)),
        .gate_terms = bool(roles & kExpertGateTerms),
        .down_terms = bool(roles & RoleBit(R::kExpertDown))};
    if (f.exl3 && (f.gate_terms || f.down_terms))
      layer.exl3_chunk = MoeRun::Chunk::Plan(f);
    layer.exl3 = f.exl3;
    layer.defer_wmma =
        !f.exl3 && f.wmma && (!(roles & kExpertTerms) || f.wmma_adapted) &&
        (l.hc_ffn.inject.empty() || l.hc_ffn.inject.type == GgmlType::kF32);
    layer.half_mix = !(roles & (RoleBit(R::kRouter) | kSharedGateTerms |
                                RoleBit(R::kSharedDown) | kExpertGateTerms)) &&
                     f.half_router && f.shared_q8 && !l.shexp_gate.exl3 &&
                     !l.shexp_up.exl3 && !sd.exl3 && f.stage_down &&
                     (f.down_half || f.down_tiled);
    layer.cache = &programs->shapes
                       .try_emplace(
                           f, MoeShapeMask(f),
                           [&](unsigned key) { return SelectMoe(f, key); },
                           [&](const MoeLayout& recipe) {
                             return BuildMoePlan(f, recipe, kernels);
                           })
                       .first->second;
    programs->layers.push_back(std::move(layer));
  };
  for (const auto& l : model_->layers())
    prepare(l);
  if (model_->has_mtp())
    prepare(model_->mtp());
  plans_.moe = std::move(programs);
}
bool Executor::Moe(const DeviceLayer& l, const float* x, float* out,
                   std::uint32_t rows, std::string* error, bool last,
                   bool defer, const std::uint16_t* rotated,
                   MoeOutput* produced, ConvertedRows converted) const {
  using namespace route;
  if (produced)
    *produced = {};
  const bool result = produced && out == s_.block_out;
  MoeRun run{*this,   l,         lora_pass_.plans->moe->layers[LayerIndex(l)],
             x,       out,       rows,
             error,   converted, rotated,
             produced};
  return run.execute((last ? FinalRow : 0U) | (result ? HalfResult : 0U) |
                     (result && defer ? DeferredResult : 0U));
}
bool Executor::MoeExperts(const DeviceLayer& l, const float* x, float* out,
                          unsigned rows, std::string* error) const {
  MoeRun run{*this, l,   lora_pass_.plans->moe->layers[LayerIndex(l)],
             x,     out, rows,
             error, {}};
  return run.execute(route::RoutedOnly);
}

bool Executor::CalibrateDecodeOverlap(std::string* error_msg) {
  decode_overlap_ = false;
  const auto& layers = model_->layers();
  // Only Q8_0 shared experts take this overlap (see Moe).
  const auto q8_shared = [](const DeviceLayer& l) {
    return l.shexp_gate.type == GgmlType::kQ8_0 &&
           l.shexp_up.type == GgmlType::kQ8_0 &&
           l.shexp_down.type == GgmlType::kQ8_0 && !l.shexp_gate.empty() &&
           l.ffn_gate_exps.exl3 == nullptr;
  };
  if (std::none_of(layers.begin(), layers.end(), q8_shared))
    return true;
  // One decode row through every layer: the weights stream from memory as
  // they do in decode instead of being reread from cache.
  std::vector<float> row(config().hidden_size);
  for (std::size_t i = 0; i < row.size(); ++i)
    row[i] = 0.1F * std::sin(static_cast<float>(i) * 0.13F);
  if (!Check(hipMemcpy(s_.mixed, row.data(), row.size() * sizeof(float),
                       hipMemcpyHostToDevice),
             "overlap calibration input", error_msg))
    return false;
  // Time eager passes, not graph replays: the fork/join cost shows up in
  // eager passes too, so they rank the layouts the same way (upstream:
  // Windows/TheRock 10.0 eager 9.8 ms serial vs 12.7 ms overlapped, replays
  // 8.9 vs 12.9 ms; capturing a graph this early left decode 0.7 % slower).
  // Alternate the layouts and keep each one's fastest pass; the first round
  // grows the GEMM tier's arena and is not timed. As upstream, this times one
  // row eagerly (host launch cost included), so it is biased against graph
  // replays; it only decides whether the joins are cheap on this runtime.
  const auto dispatch = SavedDispatch();
  double best[2] = {std::numeric_limits<double>::infinity(),
                    std::numeric_limits<double>::infinity()};
  for (int round = 0; round < 4; ++round) {
    for (int layout = 0; layout < 2; ++layout) {
      decode_overlap_ = layout == 1;
      const auto start = std::chrono::steady_clock::now();
      for (const auto& l : layers) {
        if (!q8_shared(l))
          continue;
        if (!Moe(l, s_.mixed, s_.block_out, 1, error_msg)) {
          decode_overlap_ = false;
          DispatchState() = dispatch;
          return false;
        }
      }
      if (!Check(hipStreamSynchronize(stream_), "overlap calibration",
                 error_msg)) {
        decode_overlap_ = false;
        DispatchState() = dispatch;
        return false;
      }
      const std::chrono::duration<double> elapsed =
          std::chrono::steady_clock::now() - start;
      if (round > 0)
        best[layout] = std::min(best[layout], elapsed.count());
    }
  }
  DispatchState() = dispatch;
  overlap_serial_ms_ = best[0] * 1e3;
  overlap_overlapped_ms_ = best[1] * 1e3;
  // The overlap must win by about 2 %: near-ties keep the serial layout,
  // since one eager row is only a proxy for graph-replayed decode. The
  // layouts' outputs are identical, so either choice changes only speed.
  decode_overlap_ = best[1] < 0.98 * best[0];
  return true;
}

}  // namespace gufo::models::qwen4exp::rocm
