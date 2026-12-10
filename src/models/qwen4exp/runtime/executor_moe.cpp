#include "src/families/decoder/operands.hpp"
#include "src/kernels/rocm/moe/formats.hpp"
#include "src/kernels/rocm/moe/half.hpp"
// MoE projection, expert dispatch and reduction families.
#include "src/families/decoder/moe.hpp"
#include "src/kernels/rocm/moe/route.hpp"
#include "src/models/qwen4exp/runtime/executor_internal.hpp"

namespace decoder = gufo::families::decoder;
namespace ggml = gufo::hip::ggml;
namespace gufo::models::qwen4exp::rocm {
namespace {
namespace moe = hip::moe;

using decoder::MoeFeatures;
using decoder::MoeLayout;
}  // namespace

struct Executor::MoePrograms {
  using Cache = core::plan::PlanCache<MoeLayout>;
  struct Layer {
    const Cache* cache{};
    std::array<TermWeight, 2> gates;
    TermWeight down_terms, shared_terms;
    std::vector<core::plan::BoundLaunch> exl3_chunk;
    bool wmma{}, exl3{}, defer_wmma{}, half_mix{}, decode_overlap{};
    hip::moe::RouterFusedLaunch router{};
    gufo::hip::Exl3FastMlp shared_mlp{};
    bool shared_prerotated{};
    hip::moe::HalfTileKernel half_gate{}, half_down{};
  };
  std::map<MoeFeatures, Cache> shapes;
  std::vector<Layer> layers;
};

struct Executor::MoeRun {
  Executor& e;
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
  std::uint32_t tiles{}, tile_rows{};
  bool grouped{};
  std::optional<Scratch> original;
  std::optional<LoraRowScope> tail_scope;
  std::optional<PrefillPhase> tail_phase;
  ~MoeRun() {
    if (original)
      e.s_ = *original;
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
  void fused_router() {
    layer.router(l.router.data, x, s.router, rows, l.router.rows, l.router.cols,
                 s.ids, s.weights, c.num_experts, used, e.router_fused_state_,
                 e.stream_);
  }
  void topk() {
    RouterTopK(s.router, c.num_experts + 1, s.ids, s.weights, rows,
               c.num_experts, used, e.stream_);
  }
  void topk_tiles() {
    RouterTopKTiles(s.router, c.num_experts + 1, s.ids, s.weights, rows,
                    c.num_experts, used, e.exl3_.tiles, e.exl3_.tile_count,
                    e.exl3_.route_arrivals, Exl3RouteTileRows(rows), e.stream_);
  }
  hipStream_t stream(const core::plan::BoundLaunch& op) const {
    return op.lane == core::plan::Lane::kSide ? e.runtime_.projection.stream()
                                              : e.stream_;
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
  void shared_fast(const core::plan::BoundLaunch& op) {
    auto mlp = layer.shared_mlp;
    mlp.gate_y = s.shexp_gate;
    mlp.up_y = s.shexp_up;
    mlp.out = s.shexp_out;
    auto workspace = shared_decode.projection.FastWorkspace();
    const bool pre = layer.shared_prerotated && rotated &&
                     rows <= gufo::hip::kExl3FastRotatedRows;
    if (pre) {
      workspace.input = const_cast<std::uint16_t*>(rotated);
      workspace.input_elements = shared_decode.rotated_input_elements;
    }
    gufo::hip::LaunchExl3FastMlp(mlp, x, mlp.gate->k, rows, workspace,
                                 stream(op), pre);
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
  void final_row() {
    original.emplace(s);
    e.s_ = e.RowScratch(*original, rows - 1);
    tail_scope.emplace(e, rows - 1);
    tail_phase.emplace(true);
    x += std::size_t{rows - 1} * c.hidden_size;
    out += std::size_t{rows - 1} * c.hidden_size;
    rows = 1;
    slots = used;
  }
  ggml::Rows ExpertRows() const {
    return hip::moe::ExpertRows(rows, c.num_experts, used, s.ids);
  }
  auto ExpertShape(bool down) const {
    return down ? std::pair{c.hidden_size, c.expert_ff}
                : std::pair{c.expert_ff, c.hidden_size};
  }
  template<bool Tiled, bool Down = false>
  bool indexed(ggml::Rows map, const DeviceTensor& w, const void* other,
               const void* input, float* output, float* second,
               ggml::Input format = ggml::Input::kF32) {
    map.zero_invalid = !Tiled;
    if constexpr (Tiled) {
      if (!grouped) {
        if (!Check(ggml::GroupRows(map.ids, s.rows_token, s.rows_slot,
                                   s.routed_bounds, rows, w.experts, used, used,
                                   1, 1, e.stream_),
                   "group expert rows", error))
          return false;
        grouped = true;
      }
      map.source = Down ? s.rows_slot : s.rows_token;
      map.destination = s.rows_slot;
      map.offsets = s.routed_bounds;
      if (!Check(ggml::PackTiles(static_cast<const float*>(input), s.routed_q8t,
                                 Down ? slots : rows, w.cols, e.stream_),
                 "quantize routed activations", error))
        return false;
      input = s.routed_q8t;
      format = ggml::Input::kTiledQ8;
    }
    return check(ggml::ProjectIndexed(w.type, w.data, other, input, output,
                                      second, w.rows, w.cols, map, format,
                                      e.stream_, e.compute_units_),
                 "expert projection failed");
  }
  template<bool Preq>
  bool gated_vec(const ggml::Rows& map) {
    return indexed<false>(map, l.ffn_gate_exps, l.ffn_up_exps.data,
                          Preq ? converted.q8 : x, s.gate_e, nullptr,
                          Preq ? ggml::Input::kPackedQ8 : ggml::Input::kF32);
  }
  bool pair_vec(const ggml::Rows& map) {
    return indexed<false>(map, l.ffn_gate_exps, l.ffn_up_exps.data, x, s.gate_e,
                          s.up_e);
  }
  bool pair_q4(const ggml::Rows& map) {
    return indexed<true>(map, l.ffn_gate_exps, l.ffn_up_exps.data, x, s.gate_e,
                         s.up_e);
  }
  template<auto Weight, auto Output, bool Tiled, bool Down = false>
  bool project(const ggml::Rows& map) {
    return indexed<Tiled, Down>(map, l.*Weight, nullptr, Down ? s.gate_e : x,
                                s.*Output, nullptr);
  }
  bool routed_down_terms() {
    return e.ExpertTerms(layer.down_terms, s.gate_e, s.down_e, slots, s.ids, 1,
                         used, error);
  }
  bool routed_gate_terms() {
    return e.ProjectionTerms(e.stream_, layer.gates, {s.gate_e, s.up_e}, x,
                             slots, error, {s.ids, used}, used);
  }
  void expert_swiglu() {
    Swiglu(s.gate_e, s.up_e, std::size_t{slots} * c.expert_ff, e.stream_);
  }
  bool compact() {
    tile_rows = hip::moe::HalfTileRows(slots, c.num_experts, layout->wide_map);
    tiles = hip::moe::BucketCapacity(slots, c.num_experts, tile_rows);
    return Check(
        hip::moe::BuildBuckets(
            s.ids, slots, c.num_experts, tile_rows,
            reinterpret_cast<unsigned*>(s.routed_bounds), s.rows_slot,
            {.tiles = reinterpret_cast<hip::moe::Bucket*>(s.routed_tiles),
             .size = reinterpret_cast<unsigned*>(s.routed_cursors),
             .capacity = tiles},
            e.stream_, nullptr, nullptr, 0, false, used, s.rows_token, nullptr,
            nullptr, s.routed_cursors + 1),
        "group expert tiles", error);
  }
  bool half_product(hip::moe::HalfTileKernel project, const ggml::Rows& rows,
                    const DeviceTensor& w, const void* other,
                    const __half* input, const int* gather, const float* gate,
                    float* out, __half* half) {
    const ::gufo::hip::moe::HalfTiles map{
        nullptr,
        s.routed_bounds,
        gather,
        s.rows_slot,
        tiles,
        tile_rows,
        reinterpret_cast<const hip::moe::Bucket*>(s.routed_tiles),
        reinterpret_cast<const unsigned*>(s.routed_cursors)};
    return project(w.data, other, input, map, gate, out, half, rows.ldy,
                   rows.ldx, e.stream_);
  }
  void half_input() {
    e.PrepareHalfInput(e.stream_, x, rows, c.hidden_size);
    converted.half = static_cast<const __half*>(s.x_half);
  }
  template<bool Wide>
  bool wmma_gate(const ggml::Rows& map) {
    auto* up = reinterpret_cast<__half*>(s.up_e);
    if constexpr (Wide)
      return check(half_product(layer.half_gate, map, l.ffn_gate_exps,
                                l.ffn_up_exps.data, converted.half,
                                s.rows_token, nullptr, nullptr, up),
                   "routed F16 gate/up GEMM failed");
    return check(
        half_product(layer.half_gate, map, l.ffn_gate_exps, nullptr,
                     converted.half, s.rows_token, nullptr, s.gate_e,
                     nullptr) &&
            half_product(layer.half_gate, map, l.ffn_up_exps, nullptr,
                         converted.half, s.rows_token, s.gate_e, nullptr, up),
        "routed F16 gate/up GEMM failed");
  }
  bool wmma_down(const ggml::Rows& map) {
    return check(
        half_product(layer.half_down, map, l.ffn_down_exps, nullptr,
                     reinterpret_cast<const __half*>(s.up_e), s.rows_slot,
                     nullptr, nullptr, reinterpret_cast<__half*>(s.down_e)),
        "routed F16 down GEMM failed");
  }
  bool adapted_wmma_gate(const ggml::Rows& map) {
    // The up dots occupy the not-yet-written down rows (expert_ff <= hidden).
    const auto project = [&](const DeviceTensor& w, float* dst) {
      return half_product(layer.half_gate, map, w, nullptr, converted.half,
                          s.rows_token, nullptr, dst, nullptr);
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
          error, slots);
    };
    return term(layer.gates[0], s.gate_e) && term(layer.gates[1], s.down_e);
  }
  bool adapted_wmma_down(const ggml::Rows& map) {
    auto* act = reinterpret_cast<__half*>(s.up_e);
    SwigluHalf(s.gate_e, s.down_e, act, std::size_t{slots} * c.expert_ff,
               e.stream_);
    return check(half_product(layer.half_down, map, l.ffn_down_exps, nullptr,
                              act, s.rows_slot, nullptr, nullptr,
                              reinterpret_cast<__half*>(s.down_e)),
                 "routed F16 down GEMM failed");
  }
  bool half_down_terms() {
    return e.ExpertTerms(
        layer.down_terms, {nullptr, reinterpret_cast<__half*>(s.up_e)},
        {nullptr, 0, 0, nullptr, 0, reinterpret_cast<__half*>(s.down_e)}, slots,
        {s.ids, 1, s.rows_slot, s.routed_bounds + c.num_experts, 0}, used,
        error, slots);
  }

  bool exl3_decode(const ggml::Rows& map) {
    for (std::uint32_t first = 0; first < rows;
         first += gufo::hip::kExl3FastMaxRows) {
      const auto count =
          std::min<unsigned>(gufo::hip::kExl3FastMaxRows, rows - first);
      const auto assignment = std::size_t{first} * c.num_experts_used;
      // Raw down dots: Exl3RoutedCombine restores them in the epilogue.
      Exl3RoutedMlp(l, x + std::size_t{first} * c.hidden_size,
                    map.ids + assignment, s.gate_e, s.up_e,
                    s.down_e + assignment * c.hidden_size, count, map.used,
                    e.exl3_, e.stream_, nullptr, layout->tiles, true);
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
  bool exl3_prefill(const ggml::Rows& map) {
    // Keep this route for EVERY kPrefill row, including singleton tails.
    // Selecting decode GEMV by token/bucket width changes the reduction
    // tree when a Sync/checkpoint boundary moves. X3 is a phase contract,
    // not a minimum-row heuristic; its 64-row tile never changes here.
    const auto scratch = e.Exl3PrefillView();
    // Raw down dots stay packed; the combine below restores and sums them.
    Exl3PrefillExpertsRaw(l, x, map.ids, map.pairs / map.used, map.used,
                          quant::exl3::kPrefillTileRows, scratch, e.stream_);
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
    void gate() {
      Exl3RoutedGate(r.l, x, ids, r.s.gate_e, r.s.up_e, n, r.used, r.e.exl3_,
                     r.e.stream_, nullptr, r.layout->tiles);
    }
    bool gate_terms() {
      return r.e.ProjectionTerms(r.e.stream_, r.layer.gates,
                                 {r.s.gate_e, r.s.up_e}, x, n * r.used, r.error,
                                 {ids, r.used}, r.used);
    }
    void project() {
      Exl3RoutedDown(r.l, ids, r.s.gate_e, r.s.up_e, down, n, r.used, r.e.exl3_,
                     r.e.stream_, nullptr, true);
    }
    bool down_terms() {
      return r.e.ExpertTerms(r.layer.down_terms, r.s.gate_e, down, n * r.used,
                             ids, 1, r.used, r.error);
    }
    static auto Plan(const MoeFeatures& f) {
      using namespace core::plan;
      const Buffer x{"mix"}, ids{"ids", 0, Format::kI32}, gate{"gate"},
          up{"up"}, act{"activation"}, out{"down"};
      LaunchList list{{x, ids}, {out}, {}};
      const decoder::RowLaunch op{};
      decoder::AppendMoe(list, {},
                         {.gate = op("gate", {x, ids}, {gate, up}),
                          .gate_term = op(f.gate_terms ? "gate_terms" : "",
                                          {x, ids, gate, up}, {gate, up}),
                          .down = op("down", {ids, gate, up}, {act, out}),
                          .down_term = op(f.down_terms ? "down_terms" : "",
                                          {act, ids, out}, {out})},
                         {});
      return BuildPlan(std::move(list),
                       {{"gate", FamilyKernel<&Chunk::gate>},
                        {"gate_terms", FamilyKernel<&Chunk::gate_terms>},
                        {"down", FamilyKernel<&Chunk::project>},
                        {"down_terms", FamilyKernel<&Chunk::down_terms>}});
    }
  };
  bool exl3_adapted(const ggml::Rows& map) {
    for (unsigned first = 0; first < rows;
         first += gufo::hip::kExl3FastMaxRows) {
      const decoder::ExpertOperands base{x, map.ids, nullptr, nullptr,
                                         s.down_e};
      const auto ports = base.Rows(first, c.hidden_size, used);
      const LoraRowScope scope(e, first);
      Chunk chunk{
          *this, ports.input, ports.ids, ports.routed,
          std::min<unsigned>(gufo::hip::kExl3FastMaxRows, rows - first)};
      if (!e.RunLayerPlan(layer.exl3_chunk, &chunk, error))
        return false;
    }
    return true;
  }
  template<auto Epilogue>
  void epilogue() {
    Epilogue(s.down_e, s.weights, s.shexp_out, s.router + c.num_experts,
             c.num_experts + 1, out, rows, used, c.hidden_size, e.stream_);
  }
  void epilogue_half() {
    MoeEpilogueVec4F16(reinterpret_cast<const __half*>(s.down_e), s.weights,
                       s.shexp_out, s.router + c.num_experts, c.num_experts + 1,
                       out, rows, used, c.hidden_size, e.stream_);
  }
  void exl3_combine() {
    Exl3RoutedCombine(l, s.ids, rows, used, s.down_e, s.weights, s.shexp_out,
                      s.router + c.num_experts, c.num_experts + 1, out,
                      e.stream_);
  }
  void exl3_prefill_combine() {
    Exl3PrefillCombine(l, e.Exl3PrefillView(), s.ids, rows, used, s.weights,
                       s.shexp_out, s.router + c.num_experts, c.num_experts + 1,
                       out, e.stream_);
  }
  template<MoeOutput::Kind Kind>
  void publish() {
    *produced = {Kind, &l};
  }
  static core::plan::KernelTable Kernels() {
    using R = MoeRun;
    using core::plan::FamilyKernel;
    return {
        {"router", FamilyKernel<&R::router>},
        {"fused_router", FamilyKernel<&R::fused_router>},
        {"topk", FamilyKernel<&R::topk>},
        {"topk_tiles", FamilyKernel<&R::topk_tiles>},
        {"shared_fast", FamilyKernel<&R::shared_fast>},
        {"shared_prefill", FamilyKernel<&R::shared_prefill>},
        {"shared_gate", FamilyKernel<&R::shared_gate>},
        {"shared_down", FamilyKernel<&R::shared_down<false>>},
        {"shared_half", FamilyKernel<&R::shared_half<false>>},
        {"shared_tiled", FamilyKernel<&R::shared_down<true>>},
        {"shared_narrow_half", FamilyKernel<&R::shared_half<true>>},
        {"final_row", FamilyKernel<&R::final_row>},
        {"gated_vec", decoder::ExpertKernel<&R::gated_vec<false>>},
        {"gated_preq", decoder::ExpertKernel<&R::gated_vec<true>>},
        {"pair_vec", decoder::ExpertKernel<&R::pair_vec>},
        {"pair_q4", decoder::ExpertKernel<&R::pair_q4>},
        {"expert_swiglu", FamilyKernel<&R::expert_swiglu>},
        {"compact", FamilyKernel<&R::compact>},
        {"half_input", FamilyKernel<&R::half_input>},
        {"wmma_gate", decoder::ExpertKernel<&R::wmma_gate<false>>},
        {"wide_gate", decoder::ExpertKernel<&R::wmma_gate<true>>},
        {"wmma_down", decoder::ExpertKernel<&R::wmma_down, true>},
        {"adapted_wmma_gate", decoder::ExpertKernel<&R::adapted_wmma_gate>},
        {"half_gate_terms", FamilyKernel<&R::half_gate_terms>},
        {"adapted_wmma_down",
         decoder::ExpertKernel<&R::adapted_wmma_down, true>},
        {"half_down_terms", FamilyKernel<&R::half_down_terms>},
        {"routed_gate_terms", FamilyKernel<&R::routed_gate_terms>},
        {"routed_down_terms", FamilyKernel<&R::routed_down_terms>},
        {"shared_down_terms", FamilyKernel<&R::shared_down_terms>},
        {"exl3_decode", decoder::ExpertKernel<&R::exl3_decode>},
        {"exl3_prefill", decoder::ExpertKernel<&R::exl3_prefill>},
        {"exl3_adapted", decoder::ExpertKernel<&R::exl3_adapted>},
        {"epilogue_vec", FamilyKernel<&R::epilogue<MoeEpilogue>>},
        {"epilogue_vec4", FamilyKernel<&R::epilogue<MoeEpilogueVec4>>},
        {"epilogue_half", FamilyKernel<&R::epilogue_half>},
        {"exl3_combine", FamilyKernel<&R::exl3_combine>},
        {"exl3_prefill_combine", FamilyKernel<&R::exl3_prefill_combine>},
        {"return_vec", FamilyKernel<&R::publish<MoeOutput::kVector>>},
        {"return_half", FamilyKernel<&R::publish<MoeOutput::kHalf>>},
        {"return_exl3", FamilyKernel<&R::publish<MoeOutput::kExl3>>},
        {"gate_raw",
         decoder::ExpertKernel<&R::project<&DeviceLayer::ffn_gate_exps,
                                           &Scratch::gate_e, true, false>>},
        {"gate_vec",
         decoder::ExpertKernel<&R::project<&DeviceLayer::ffn_gate_exps,
                                           &Scratch::gate_e, false, false>>},
        {"up_raw",
         decoder::ExpertKernel<&R::project<&DeviceLayer::ffn_up_exps,
                                           &Scratch::up_e, true, false>>},
        {"up_vec",
         decoder::ExpertKernel<&R::project<&DeviceLayer::ffn_up_exps,
                                           &Scratch::up_e, false, false>>},
        {"down_raw",
         decoder::ExpertKernel<&R::project<&DeviceLayer::ffn_down_exps,
                                           &Scratch::down_e, true, true>,
                               true>},
        {"down_vec",
         decoder::ExpertKernel<&R::project<&DeviceLayer::ffn_down_exps,
                                           &Scratch::down_e, false, true>,
                               true>},
    };
  }
  bool execute(unsigned mode) {
    using namespace route;
    using namespace decoder;
    const unsigned key =
        mode | (prefill_phase ? PrefillMoe : 0U) |
        (MatrixRows(rows) ? WideRows : 0U) |
        (ExpertMatrixRows(rows) ? MatrixExperts : 0U) |
        ((prefill_phase || slots > 4 * kVecBatch) && MatrixRows(rows)
             ? MatrixSlots
             : 0U) |
        (rows <= e.scratch_rows_ ? FitsMoe : 0U) |
        (quant::exl3::OverlapSharedPrefill(rows) && rows <= e.scratch_rows_ &&
                 e.exl3_shared_workspace_.input
             ? EarlyShared
             : 0U) |
        (e.stream_ != e.runtime_.projection.stream() &&
                 (reinterpret_cast<std::uintptr_t>(x) % 16) == 0
             ? FuseRouter
             : 0U) |
        (rows <= gufo::hip::kExl3FastMaxRows &&
                 slots <= kExl3FusedTileAssignments
             ? TilesReady
             : 0U) |
        (e.decode_overlap_ ? DecodeOverlap : 0U) |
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
                                           const DeviceMixer* next,
                                           bool adjacent) const {
  const auto& layer = lora_pass_.plans->moe->layers[LayerIndex(l)];
  const bool defer = layer.defer_wmma && ExpertMatrixRows(rows);
  const bool wide = WideMixer(next) && MatrixRows(rows);
  const bool half =
      wide && defer && layer.half_mix && prefill_phase && rows <= scratch_rows_;
  return {wide ? defer : layer.exl3 && layer.exl3_chunk.empty(), half,
          layer.exl3 ? prefill_phase : adjacent && FusedMixer(*next, rows)};
}

bool Executor::MoeSumJoinsMixer(const Session& session, std::uint32_t il,
                                std::uint32_t rows) const {
  // TrunkCall::Feed's next_mixer: the next attention mixer, with no
  // residual projection, observer, detector or DFlash tap in between.
  const auto& l = model_->layers()[il];
  const auto* next = NextMixer(il, ResidualAbliteration(session) != nullptr);
  if (prefill_phase || next == nullptr || next->norm.empty() ||
      session.activation_observer_ || Detects(session) ||
      (session.dflash_taps_ && DFlashTapSlot(il).has_value()))
    return false;
  // MoeFinish::kReturnVec (F32 rows deferred to the combine), fused by the
  // combine unless the MLP output is ablated (CombineKey::Ablate).
  const auto& layer = lora_pass_.plans->moe->layers[LayerIndex(l)];
  return !layer.exl3 && config().num_experts_used <= kFusedMoeEpilogueSlots &&
         FfnRoutesFor(l, rows, next, true).defer_epilogue &&
         !AbliterationAt(session, il, true).on();
}

void Executor::PrepareMoePlans() {
  using namespace route;
  using namespace decoder;
  auto programs = std::make_shared<MoePrograms>();
  const auto kernels = MoeRun::Kernels();
  const auto& half = hip::moe::SharedHalfTileRegistry();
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
    layer.half_gate =
        half.Resolve(hip::moe::kHalfTileGateUp, a.type, {a.rows, a.cols});
    layer.half_down =
        half.Resolve(hip::moe::kHalfTileDown, d.type, {d.rows, d.cols});

    const auto router = moe::DescribeBank(l.router);
    const auto gate = moe::DescribeBank(a), up = moe::DescribeBank(b),
               down = moe::DescribeBank(d);
    const auto shared_gate = moe::DescribeBank(l.shexp_gate);
    const auto shared_up = moe::DescribeBank(l.shexp_up);
    const auto shared_down = moe::DescribeBank(sd);
    if (router.present && router.format)
      layer.router = moe::ResolveFusedRouter(*router.format);
    const bool full_shared = l.shexp_gate.is_full_descriptor() &&
                             l.shexp_up.is_full_descriptor() &&
                             sd.is_full_descriptor();
    const bool same = PairedBank(gate, up);
    layer.wmma =
        layer.half_gate && layer.half_down && same && c.expert_ff % 64 == 0;
    const bool routed_descriptor = Supports(moe::kDescriptor, gate);
    const bool shared_packed = Supports(moe::kShared, shared_gate) &&
                               Supports(moe::kShared, shared_up) &&
                               Supports(moe::kShared, shared_down);
    const auto& p = exl3_.projection;
    const auto ws = p.FastWorkspace();
    layer.shared_mlp = {l.shexp_gate.exl3, l.shexp_up.exl3, sd.exl3, nullptr,
                        nullptr,           nullptr,         sd.rows};
    auto pre = ws;
    pre.input = exl3_.rotated_input;
    pre.input_elements = exl3_.rotated_input_elements;
    layer.shared_prerotated =
        full_shared && gufo::hip::Exl3FastMlpSupported(layer.shared_mlp, pre);
    const MoeFeatures f{
        .exl3 = routed_descriptor,
        .tile_router = routed_descriptor && exl3_.route_arrivals,
        .fused_router =
            layer.router && !(roles & RoleBit(R::kRouter)) &&
            format_.fused_decode_kernels &&
            l.router.rows == c.num_experts + 1 &&
            hip::moe::RouterFusedShape(
                l.router.data, s_.mixed, 1, l.router.rows, l.router.cols,
                c.num_experts, c.num_experts_used, router_fused_state_),
        .half_router = !format_.stable_projections &&
                       Supports(moe::kHalfRouter, router) &&
                       l.router.cols == c.hidden_size,
        .shared_exl3 = full_shared && SideBranchAvailable(),
        .shared_fast = full_shared &&
                       gufo::hip::Exl3FastMlpSupported(layer.shared_mlp, ws),
        .shared_prefill = full_shared,
        .group_gate = Supports(moe::kDescriptor, shared_gate) &&
                      Supports(moe::kDescriptor, shared_up) &&
                      l.shexp_gate.cols == l.shexp_up.cols,
        .can_fork = runtime_.projection.stream() &&
                    runtime_.projection.start() && runtime_.projection.done(),
        .shared_q8 = shared_packed,
        .down_half = Supports(moe::kSharedHalf, shared_down) &&
                     DenseF16Shape(sd.rows, sd.cols) &&
                     sd.cols <= model_->max_half_cols(),
        .down_tiled = Supports(moe::kSharedTiled, shared_down),
        .stage_down = sd.cols == l.shexp_up.rows,
        .trim_final = Supports(moe::kRouted, gate) &&
                      Supports(moe::kRouted, up) &&
                      Supports(moe::kRouted, down),
        .pair = same,
        .pair_q4 = same && Supports(moe::kTiledPair, gate),
        .gated_vector =
            same && Supports(moe::kGatedPair, gate, c.num_experts_used),
        .wmma = layer.wmma,
        .wmma_adapted = c.expert_ff <= c.hidden_size,
        .defer_vec = c.num_experts_used <= kFusedMoeEpilogueSlots,
        .shared_gate_terms = bool(roles & kSharedGateTerms),
        .shared_down_terms = bool(roles & RoleBit(R::kSharedDown)),
        .gate_terms = bool(roles & kExpertGateTerms),
        .down_terms = bool(roles & RoleBit(R::kExpertDown))};
    if (f.exl3 && (f.gate_terms || f.down_terms))
      layer.exl3_chunk = MoeRun::Chunk::Plan(f);
    layer.exl3 = routed_descriptor;
    layer.decode_overlap = shared_packed && !routed_descriptor;
    layer.defer_wmma =
        !f.exl3 && f.wmma && (!(roles & kExpertTerms) || f.wmma_adapted) &&
        (l.hc_ffn.inject.empty() ||
         Supports(moe::kInject, moe::DescribeBank(l.hc_ffn.inject)));
    layer.half_mix = !(roles & (RoleBit(R::kRouter) | kSharedGateTerms |
                                RoleBit(R::kSharedDown) | kExpertGateTerms)) &&
                     f.half_router && f.shared_q8 && f.stage_down &&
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
                   MoeOutput* produced, ConvertedRows converted) {
  using namespace route;
  using namespace decoder;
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
                          unsigned rows, std::string* error) {
  MoeRun run{*this, l,   lora_pass_.plans->moe->layers[LayerIndex(l)],
             x,     out, rows,
             error, {}};
  return run.execute(decoder::RoutedOnly);
}

bool Executor::CalibrateDecodeOverlap(std::string* error_msg) {
  decode_overlap_ = false;
  const auto& layers = model_->layers();
  const auto overlap = [&](const DeviceLayer& l) {
    return lora_pass_.plans->moe->layers[LayerIndex(l)].decode_overlap;
  };
  if (std::none_of(layers.begin(), layers.end(), overlap))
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
  double best[2] = {std::numeric_limits<double>::infinity(),
                    std::numeric_limits<double>::infinity()};
  for (int round = 0; round < 4; ++round) {
    for (int layout = 0; layout < 2; ++layout) {
      decode_overlap_ = layout == 1;
      const auto start = std::chrono::steady_clock::now();
      for (const auto& l : layers) {
        if (!overlap(l))
          continue;
        if (!Moe(l, s_.mixed, s_.block_out, 1, error_msg)) {
          decode_overlap_ = false;
          return false;
        }
      }
      if (!Check(hipStreamSynchronize(stream_), "overlap calibration",
                 error_msg)) {
        decode_overlap_ = false;
        return false;
      }
      const std::chrono::duration<double> elapsed =
          std::chrono::steady_clock::now() - start;
      if (round > 0)
        best[layout] = std::min(best[layout], elapsed.count());
    }
  }
  overlap_serial_ms_ = best[0] * 1e3;
  overlap_overlapped_ms_ = best[1] * 1e3;
  // The overlap must win by about 2 %: near-ties keep the serial layout,
  // since one eager row is only a proxy for graph-replayed decode. The
  // layouts' outputs are identical, so either choice changes only speed.
  decode_overlap_ = best[1] < 0.98 * best[0];
  return true;
}

}  // namespace gufo::models::qwen4exp::rocm
