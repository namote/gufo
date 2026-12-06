// Dense projections: Q8 activation inputs, GGUF/F16/EXL3 dense GEMM
// routes, EXL3 rotated-input slabs and grouped projections.

#include <tuple>

#include "src/core/adapt/add_term_plan.hpp"
#include "src/models/qwen4exp/kernels/rocm/dense_launch.hpp"
#include "src/models/qwen4exp/runtime/dense_plan.hpp"
#include "src/models/qwen4exp/runtime/executor_internal.hpp"

namespace gufo::models::qwen4exp::rocm {

/// Column-tile width for the routed expert GEMMs: the tile at or above twice
/// the mean bucket, so most experts fit one tile with little padding.
int RoutedTileCols(std::uint32_t n_tokens, std::uint32_t n_used,
                   std::uint32_t n_experts) {
  const std::uint32_t mean =
      std::max<std::uint32_t>(1, n_tokens * n_used / std::max(n_experts, 1u));
  for (int cols = 16; cols < 80; cols += 16) {
    if (static_cast<std::uint32_t>(cols) >= 2 * mean) {
      return cols;
    }
  }
  return 80;
}

bool Executor::Quantize(hipStream_t stream, const float* x,
                        std::uint32_t n_tokens, std::uint32_t k, Q8Input* q,
                        std::string* error_msg, const void* ready) const {
  q->x = x;
  q->data = nullptr;
  q->n = n_tokens;
  q->k = k;
  if (ready) {
    q->data = ready;
    return true;
  }
  void* slot = s_.x_q8[stream == side_stream_];
  if (qfn_mmq_quantize_q8_1(x, slot, static_cast<int>(n_tokens),
                            static_cast<int>(k), stream) != 0) {
    AssignError(error_msg, "activation quantization failed");
    return false;
  }
  q->data = slot;
  return true;
}

// Bound once for a resident weight or a group with one shared input. Run
// after all pieces of the projection so session row spans remain intact.
struct Executor::ProjectionCall {
  const Executor& e;
  hipStream_t stream;
  std::span<const TermWeight> weights;
  std::initializer_list<float*> outputs;
  const float* x;
  unsigned rows;
  std::string* error;
  bool apply() {
    return e.ProjectionTerms(stream, weights, outputs, x, rows, error);
  }
  static auto Bind(bool present) {
    return adapt::BindAddTerm(
        present, adapt::AddTerm::kLora,
        core::plan::FamilyKernel<ProjectionCall, &ProjectionCall::apply>);
  }
  bool run(std::span<const core::plan::BoundLaunch> plan) {
    return adapt::RunAddTerm(plan, this);
  }
};

struct Executor::DenseRun {
  const Executor& e;
  ProjectionLaunch launch;
  const DeviceTensor& w;
  const float* x;
  float* out;
  std::uint32_t rows;
  const route::DenseLayout& layout;
  PlainPrefillLaunch plain;
  SmallGemmLaunch small;
  Exl3DecodeLaunch decode;
  const std::vector<BlasLt::Plan*>* library;
  std::string* error;

  bool head() {
    const auto& head = e.model_->output_q6k();
    if (qfn_mmq_q6_K_dense_vec_preq(head.data, launch.input.q8, out, head.rows,
                                    rows, head.cols, launch.stream) == 0)
      return true;
    AssignError(error, "Q6_K output head projection failed");
    return false;
  }
  bool exl3_prefill() {
    return e.Exl3DensePrefill({&w}, {out}, x, rows, error, nullptr,
                              launch.stream, launch.rotated_input, false);
  }
  bool exl3() {
    try {
      decode(w, x, out, rows, launch.scratch, launch.stream,
             launch.rotated_input, nullptr, nullptr);
      return true;
    } catch (const std::exception& ex) {
      AssignError(error, ex.what());
      return false;
    }
  }
  bool plain_prefill() {
    return e.PlainDensePrefill(launch.stream, w, plain, launch.input.half, out,
                               rows, error);
  }
  bool small_gemm() {
    small(w.data, x, out, rows, w.rows, w.cols, launch.stream);
    return true;
  }
  bool stable() {
    small_gemm();
    return Check(hipGetLastError(), "stable projection", error);
  }
  bool sgemm() {
    const float alpha = 1, beta = 0;
    if (hipblasSgemm(e.blas_, HIPBLAS_OP_T, HIPBLAS_OP_N, w.rows, rows, w.cols,
                     &alpha, w.f32(), w.cols, x, w.cols, &beta, out,
                     w.rows) == HIPBLAS_STATUS_SUCCESS)
      return true;
    AssignError(error, "hipBLAS GEMM failed");
    return false;
  }
  bool hgemm() {
    return UnquantizedF16Gemm(w.data, launch.input.half, out, rows, w.rows,
                              w.cols, launch.stream);
  }
  bool bgemm() {
    return DenseBf16Gemm(w.data, launch.input.half, out, rows, w.rows, w.cols,
                         launch.stream);
  }
  bool library_gemm() {
    return e.blaslt_->Run(*(*library)[rows], w.data, launch.input.half, out,
                          error);
  }
  template<bool Bfloat>
  bool narrow() {
    if (w.cols > e.half_input_cols_) {
      AssignError(error, "dense input exceeds half scratch");
      return false;
    }
    void* destination = e.s_.x_half;
    // A mixer supplied its F16 rows to several consumers. BF16 has a
    // different encoding and must not overwrite that producer's slot.
    if constexpr (Bfloat) {
      if (launch.input.half == e.s_.x_half) {
        if (w.cols > e.config().HcDim()) {
          AssignError(error, "BF16 conversion exceeds norm scratch");
          return false;
        }
        destination = e.s_.xn_half;
      }
    }
    NarrowActivations(x, destination, Bfloat, std::size_t{rows} * w.cols,
                      launch.stream);
    launch.input.half = static_cast<const __half*>(destination);
    return true;
  }
  bool tile() {
    QuantizeQ8Tiled(x, e.s_.x_q8t, rows, w.cols, launch.stream);
    launch.input.tiled = e.s_.x_q8t;
    return true;
  }
  bool half_gemm() {
    if (DenseF16Gemm(w.data, launch.input.half, out, rows, w.rows, w.cols,
                     launch.stream))
      return true;
    AssignError(error, "dense F16 GEMM failed");
    return false;
  }
  bool tiled_gemm() {
    if (W8A8Gemm(w.data, launch.input.tiled, out, rows, w.rows, w.cols,
                 launch.stream))
      return true;
    AssignError(error, "W8A8 GEMM failed");
    return false;
  }
  bool pack_rows() {
    Q8Input q;
    if (!e.Quantize(launch.stream, x, rows, w.cols, &q, error))
      return false;
    launch.input.q8 = q.data;
    return true;
  }
  bool pack_batch() {
    if (!e.QuantizeBatch(x, rows, w.cols, error))
      return false;
    launch.input.q8 = e.s_.x_q8t;
    return true;
  }
  bool vec_rows(unsigned first, unsigned count) {
    const auto* q = static_cast<const std::uint8_t*>(launch.input.q8) +
                    qfn_mmq_q8_1_bytes(first, w.cols);
    if (qfn_mmq_q8_0_dense_vec_preq(w.data, nullptr, q,
                                    out + std::size_t{first} * w.rows, w.rows,
                                    count, w.cols, launch.stream) == 0)
      return true;
    AssignError(error, "Q8_0 GEMV failed");
    return false;
  }
  bool vec() { return vec_rows(0, rows); }
  bool batch_vec() {
    const auto chunk = layout.chunk;
    const auto whole = layout.group_full ? rows / chunk * chunk : 0U;
    if (whole && !vec_rows(0, whole))
      return false;
    for (auto first = whole; first < rows; first += chunk)
      if (!vec_rows(first, std::min(chunk, rows - first)))
        return false;
    return true;
  }
  static core::plan::KernelTable Kernels() {
    using D = DenseRun;
    using core::plan::FamilyKernel;
    return {{"head_q6", FamilyKernel<D, &D::head>},
            {"exl3", FamilyKernel<D, &D::exl3>},
            {"exl3_prefill", FamilyKernel<D, &D::exl3_prefill>},
            {"stable", FamilyKernel<D, &D::stable>},
            {"plain_prefill", FamilyKernel<D, &D::plain_prefill>},
            {"small", FamilyKernel<D, &D::small_gemm>},
            {"sgemm", FamilyKernel<D, &D::sgemm>},
            {"hgemm", FamilyKernel<D, &D::hgemm>},
            {"bgemm", FamilyKernel<D, &D::bgemm>},
            {"half_gemm", FamilyKernel<D, &D::half_gemm>},
            {"tiled_gemm", FamilyKernel<D, &D::tiled_gemm>},
            {"vec", FamilyKernel<D, &D::vec>},
            {"batch_vec", FamilyKernel<D, &D::batch_vec>},
            {"pack_rows", FamilyKernel<D, &D::pack_rows>},
            {"pack_batch", FamilyKernel<D, &D::pack_batch>},
            {"tile", FamilyKernel<D, &D::tile>},
            {"half", FamilyKernel<D, &D::narrow<false>>},
            {"bfloat", FamilyKernel<D, &D::narrow<true>>}};
  }
};

struct Executor::GatedCall {
  const Executor& e;
  ProjectionLaunch launch;
  const DeviceTensor& up;
  const DeviceTensor& gate;
  const float* x;
  float* out;
  unsigned rows;
  std::string* error;
  std::span<const TermWeight> bindings;
  GatedRows result{GatedRows::kF32};
  bool pair() {
    return e.DenseImpl(launch, gate, x, out, rows, error) &&
           e.DenseImpl(launch, up, x, e.s_.shexp_gate, rows, error);
  }
  bool terms() {
    return e.ProjectionTerms(launch.stream, bindings, {out, e.s_.shexp_gate}, x,
                             rows, error);
  }
  bool group() {
    return e.Exl3DensePrefill({&gate, &up}, {out, e.s_.shexp_gate}, x, rows,
                              error, nullptr, launch.stream, nullptr, false);
  }
  bool fused() {
    Q8Input q;
    if (!e.Quantize(launch.stream, x, rows, up.cols, &q, error,
                    launch.input.q8))
      return false;
    if (qfn_mmq_q8_0_dense_vec_preq(up.data, gate.data, q.data, out, up.rows,
                                    rows, up.cols, launch.stream) == 0)
      return true;
    AssignError(error, "gated Q8_0 GEMV failed");
    return false;
  }
  bool swiglu() {
    Swiglu(out, e.s_.shexp_gate, std::size_t{rows} * up.rows, launch.stream);
    return true;
  }
  bool half() {
    SwigluHalf(out, e.s_.shexp_gate, e.s_.shexp_half,
               std::size_t{rows} * up.rows, launch.stream);
    result = GatedRows::kF16;
    return true;
  }
  bool tiled() {
    result = GatedRows::kTiledQ8;
    return SwigluQ8Tiled(out, e.s_.shexp_gate, e.s_.x_q8t, rows, up.rows,
                         launch.stream);
  }
  enum class Route { kPair, kGroup, kFused, kHalf, kTiled };
  using Cache = core::plan::PlanCache<Route>;
  static auto Plan(Route r, bool terms) {
    using namespace core::plan;
    using G = GatedCall;
    const KernelTable kernels{{"pair", FamilyKernel<G, &G::pair>},
                              {"group", FamilyKernel<G, &G::group>},
                              {"terms", FamilyKernel<G, &G::terms>},
                              {"fused", FamilyKernel<G, &G::fused>},
                              {"swiglu", FamilyKernel<G, &G::swiglu>},
                              {"swiglu_half", FamilyKernel<G, &G::half>},
                              {"swiglu_tiled", FamilyKernel<G, &G::tiled>}};
    const Buffer x{"mixed"}, a{"gate"}, b{"up"};
    const auto format = r == Route::kHalf    ? Format::kF16
                        : r == Route::kTiled ? Format::kQ8
                                             : Format::kF32;
    const Buffer y{"shared_activation", 0, format};
    LaunchList list{{x}, {y}, {}};
    const auto shape = Shape::PassRows();
    if (r == Route::kFused)
      list.launches.push_back({"fused", shape, {x}, {y}});
    else {
      list.launches.push_back(
          {r == Route::kGroup ? "group" : "pair", shape, {x}, {a, b}});
      if (terms)
        adapt::AppendAddTerm(list, adapt::AddTerm::kLora,
                             {"terms", shape, {x, a, b}, {a, b}});
      list.launches.push_back({r == Route::kHalf    ? "swiglu_half"
                               : r == Route::kTiled ? "swiglu_tiled"
                                                    : "swiglu",
                               shape,
                               {a, b},
                               {y}});
    }
    return BuildPlan(std::move(list), kernels);
  }
};

namespace {
using GroupKey = std::array<const DeviceTensor*, 3>;
GroupKey GroupOf(std::span<const DeviceTensor* const> weights) {
  GroupKey key{};
  if (weights.empty() || weights.size() > key.size())
    throw std::invalid_argument("EXL3 dense group requires 1..3 projections");
  std::copy(weights.begin(), weights.end(), key.begin());
  return key;
}
}  // namespace

struct Executor::DenseGroup {
  GroupKey weights;
  std::array<TermWeight, std::tuple_size_v<GroupKey>> bindings{};
  std::array<unsigned, 3> order{0, 1, 2}, end{};
  unsigned outputs{}, count{};
  bool sliced{}, direct{}, fast{}, prefill{};
  Exl3InputSlabs slab{};
  using Program = std::vector<core::plan::BoundLaunch>;
  std::array<Program, 2> prefill_plans, decode_plans;
  Program terms;
};

struct Executor::GroupRun {
  const Executor& e;
  const DenseGroup& g;
  std::span<float* const> outputs;
  const float* x;
  unsigned rows;
  std::string* error;
  hipStream_t stream;
  const std::uint16_t* produced;
  std::uint16_t* rotated;
  gufo::hip::Exl3RotateProblem* rotations;
  gufo::hip::Exl3GemmProblem* gemms;
  std::size_t shape_basis{};
  unsigned first{}, n{};
  bool prepare() {
    const auto k = g.weights[0]->cols;
    std::array<Exl3DensePrefillProblem, 3> problems{};
    for (unsigned i = 0; i < g.count; ++i) {
      const auto idx = g.order[i];
      const auto& w = *g.weights[idx];
      const auto& l = *w.exl3;
      if (g.sliced && !g.direct &&
          e.exl3_.slice_elements < std::size_t{n} * l.n) {
        AssignError(error, "EXL3 dense prefill slice exceeds scratch");
        return false;
      }
      const auto begin = g.direct ? w.output_begin : 0U;
      problems[i] = {l.trellis + std::size_t{begin} / 16 * l.rate.TileWords(),
                     l.suh,
                     l.svh + begin,
                     x + std::size_t{first} * k,
                     k,
                     rotated + i * std::size_t{n} * k,
                     g.sliced && !g.direct
                         ? e.exl3_.slice
                         : outputs[idx] + std::size_t{first} * w.rows,
                     n,
                     g.direct ? l.n : 0};
    }
    PrepareExl3DensePrefill(std::span(problems.data(), g.count), rotations,
                            gemms, stream);
    return true;
  }
  bool rotate() {
    gufo::hip::LaunchExl3RotateRowsGrouped(rotations, g.count, n,
                                           g.weights[0]->cols, stream);
    return true;
  }
  bool gemm() {
    for (unsigned i = 0; i < g.count; i = g.end[i]) {
      const auto& w = *g.weights[g.order[i]];
      const auto& l = *w.exl3;
      gufo::hip::LaunchExl3PrefillGemmGrouped(
          gemms + i, g.end[i] - i, n, w.cols, g.direct ? w.rows : l.n, l.rate,
          l.codebook, false, stream, g.direct);
      if (e.diagnostics_active_)
        ++e.cycle_diagnostics_.prefill_dense_gemm_groups;
    }
    return true;
  }
  bool copy() {
    for (unsigned i = 0; i < g.outputs; ++i) {
      const auto& w = *g.weights[i];
      if (!Check(hipMemcpy2DAsync(
                     outputs[i] + std::size_t{first} * w.rows,
                     w.rows * sizeof(float), e.exl3_.slice + w.output_begin,
                     w.exl3->n * sizeof(float), w.rows * sizeof(float), n,
                     hipMemcpyDeviceToDevice, stream),
                 "EXL3 dense prefill slice", error))
        return false;
    }
    return true;
  }
  template<bool Pre>
  bool fast() {
    const auto& p = e.exl3_.projection;
    const gufo::hip::Exl3FastWorkspace ws{
        Pre ? const_cast<std::uint16_t*>(produced) : p.fast_input,
        Pre ? e.exl3_.rotated_input_elements : p.fast_input_elements,
        p.fast_counters,
        p.fast_counter_count,
        p.fast_down_input,
        p.fast_down_input_elements};
    std::array<gufo::hip::Exl3FastTarget, 3> targets{};
    for (unsigned i = 0; i < g.outputs; ++i) {
      const auto& w = *g.weights[i];
      targets[i] = {w.exl3, outputs[i] + std::size_t{first} * w.rows, w.rows};
    }
    const auto k = g.weights[0]->cols;
    gufo::hip::LaunchExl3FastProjections(std::span(targets.data(), g.outputs),
                                         x + std::size_t{first} * k, k, n, ws,
                                         stream, Pre, shape_basis);
    return true;
  }
  bool separate() {
    for (unsigned i = 0; i < g.outputs; ++i)
      if (!e.DenseImpl({stream, e.exl3_}, *g.weights[i], x, outputs[i], rows,
                       error))
        return false;
    return true;
  }
  static core::plan::KernelTable Kernels() {
    using G = GroupRun;
    using core::plan::FamilyKernel;
    return {{"prepare", FamilyKernel<G, &G::prepare>},
            {"rotate", FamilyKernel<G, &G::rotate>},
            {"gemm", FamilyKernel<G, &G::gemm>},
            {"copy", FamilyKernel<G, &G::copy>},
            {"fast", FamilyKernel<G, &G::fast<false>>},
            {"produced", FamilyKernel<G, &G::fast<true>>},
            {"separate", FamilyKernel<G, &G::separate>}};
  }
};

struct Executor::DensePrograms {
  std::vector<bool> mixer_half;
  std::map<GroupKey, std::shared_ptr<const DenseGroup>> groups;
  struct Gated {
    Gated(std::array<TermWeight, 2> operands, auto classify, auto build)
        : plans(15, classify, build), bindings(operands) {}
    GatedCall::Cache plans;
    std::array<TermWeight, 2> bindings;
  };
  std::map<const DeviceTensor*, Gated> gated;
  struct Weight {
    const route::DensePlans* plans;
    TermWeight binding;
    DenseGroup::Program terms;
    PlainPrefillLaunch plain;
    SmallGemmLaunch small;
    bool half_route;
    std::array<Exl3DecodeKernels, 2> decode;
    const std::vector<BlasLt::Plan*>* library;
  };
  std::map<std::tuple<hipDataType, unsigned, unsigned>,
           std::vector<BlasLt::Plan*>>
      library;
  std::map<route::DenseGeometry, route::DensePlans> layouts;
  std::unordered_map<const DeviceTensor*, Weight> weights;
};

std::shared_ptr<const Executor::DenseGroup> Executor::PrepareDenseGroup(
    std::initializer_list<const DeviceTensor*> weights) const {
  auto g = std::make_shared<DenseGroup>();
  std::ranges::transform(weights, g->bindings.begin(),
                         [&](auto* w) { return BindTermWeight(*w); });
  g->terms = ProjectionCall::Bind(std::ranges::any_of(
      g->bindings, [](const auto& w) { return !w.parts.empty(); }));
  g->weights = GroupOf(weights);
  g->outputs = weights.size();
  g->count = g->outputs;
  g->slab = CompileExl3Slabs(weights);
  g->fast = Exl3FastGroup(weights);
  const auto& first = **weights.begin();
  g->prefill = std::ranges::all_of(weights, [&](const auto* w) {
    return w->exl3 && w->experts == 1 && w->cols == first.cols &&
           w->exl3->k == first.cols &&
           gufo::hip::Exl3PrefillSupported(*w->exl3) &&
           std::uint64_t{w->output_begin} + w->rows <= w->exl3->n;
  });
  if (g->prefill) {
    g->sliced = std::ranges::any_of(weights, [](const auto* w) {
      return w->output_begin || w->rows != w->exl3->n;
    });
    if (g->sliced) {
      g->prefill = std::ranges::all_of(
          weights, [&](const auto* w) { return w->exl3 == first.exl3; });
      g->count = 1;
      g->direct = g->outputs == 1 && first.output_begin % 128 == 0 &&
                  first.rows % 128 == 0;
      g->fast = false;
    }
    const auto geometry = [&](unsigned i) {
      const auto& l = *g->weights[i]->exl3;
      return std::tuple{l.n, l.rate.bits, l.rate.half, l.codebook};
    };
    std::sort(g->order.begin(), g->order.begin() + g->count,
              [&](auto a, auto b) { return geometry(a) < geometry(b); });
    for (unsigned i = 0; i < g->count;) {
      unsigned end = i + 1;
      while (end < g->count && geometry(g->order[end]) == geometry(g->order[i]))
        ++end;
      g->end[i] = end;
      i = end;
    }
  }
  using namespace core::plan;
  const auto kernels = GroupRun::Kernels();
  const Buffer x{"x"}, rotated{"rotated", 0, Format::kF16},
      args{"arguments", 0, Format::kBytes}, y{"out"}, parent{"parent"};
  const auto shape = Shape::PassRows();
  for (bool pre : {false, true}) {
    if (g->prefill) {
      LaunchList list{{x}, {y}, {{"prepare", shape, {x}, {args}}}};
      if (pre)
        list.inputs.push_back(rotated);
      else
        list.launches.push_back({"rotate", shape, {args, x}, {rotated}});
      const bool copy = g->sliced && !g->direct;
      list.launches.push_back(
          {"gemm", shape, {args, rotated}, {copy ? parent : y}});
      if (copy)
        list.launches.push_back({"copy", shape, {parent}, {y}});
      g->prefill_plans[pre] = BuildPlan(std::move(list), kernels);
    }
    const Buffer in = pre && g->fast ? rotated : x;
    g->decode_plans[pre] =
        BuildPlan({{in},
                   {y},
                   {{g->fast ? (pre ? "produced" : "fast") : "separate",
                     shape,
                     {in},
                     {y}}}},
                  kernels);
  }
  return g;
}

bool Executor::RunDenseGroup(const DenseGroup& g,
                             std::initializer_list<float*> outputs,
                             const float* x, unsigned rows, std::string* error,
                             const Exl3DenseWorkspace* workspace,
                             hipStream_t stream, const std::uint16_t* produced,
                             bool prefill, std::size_t shape_basis) const {
  if (outputs.size() != g.outputs || (prefill && !g.prefill)) {
    AssignError(error, "unsupported EXL3 group geometry or precision");
    return false;
  }
  if (!rows)
    return true;
  auto [slab, capacity] = Exl3DenseRotationSlab();
  if (workspace) {
    slab = workspace->input;
    capacity = workspace->elements;
  }
  GroupRun call{*this,
                g,
                outputs,
                x,
                rows,
                error,
                stream ? stream : stream_,
                produced,
                slab,
                workspace ? workspace->rotations : exl3_dense_rotations_,
                workspace ? workspace->gemms : exl3_dense_gemms_,
                shape_basis};
  const auto k = g.weights[0]->cols;
  const unsigned piece =
      prefill ? static_cast<unsigned>(std::min<std::size_t>(
                    scratch_rows_, capacity / (g.count * k)))
              : (g.fast && !produced
                     ? static_cast<unsigned>(gufo::hip::kExl3FastMaxRows)
                     : rows);
  if (prefill && (!slab || !piece || !call.rotations || !call.gemms)) {
    AssignError(error, "EXL3 dense prefill exceeds rotation scratch");
    return false;
  }
  const bool pre =
      prefill ? (produced == slab && g.count == 1 && !g.sliced && rows <= piece)
              : produced != nullptr;
  const auto& program = prefill ? g.prefill_plans[pre] : g.decode_plans[pre];
  try {
    for (call.first = 0; call.first < rows; call.first += piece) {
      call.n = std::min(piece, rows - call.first);
      if (!RunLayerPlan(program, &call, error))
        return false;
      if (prefill && diagnostics_active_) {
        cycle_diagnostics_.prefill_dense_rows +=
            std::uint64_t{call.n} * g.count;
        ++cycle_diagnostics_.prefill_dense_rotation_groups;
        cycle_diagnostics_.prefill_dense_prerotated += pre;
      }
    }
    return true;
  } catch (const std::exception& ex) {
    AssignError(error, ex.what());
    return false;
  }
}

void Executor::PrepareDensePlans(const DeviceTensor* packed_kv) {
  const auto& c = config();
  const auto kernels = DenseRun::Kernels();
  auto cache = std::make_shared<DensePrograms>();
  using W = route::DenseWeight;
  const auto group = [&](std::initializer_list<const DeviceTensor*> weights) {
    if (std::ranges::any_of(weights,
                            [](const auto* w) { return w->exl3 != nullptr; }))
      cache->groups.try_emplace(GroupOf(weights), PrepareDenseGroup(weights));
  };
  auto bind = [&](const DeviceTensor& w, const DeviceTensor& slot,
                  bool head = false) {
    if (w.empty() || !w.rows || !w.cols)
      return;
    if (w.exl3 && &w == &slot)
      group({&slot});
    const auto family = head                        ? W::kQ6Head
                        : w.exl3                    ? W::kExl3
                        : w.type == GgmlType::kQ8_0 ? W::kQ8
                        : w.type == GgmlType::kF32  ? W::kFloat
                        : w.type == GgmlType::kBF16 ? W::kBfloat
                                                    : W::kHalf;
    const auto chunk = [&](unsigned rows) {
      return route::WideBatchChunk(routes_.wide_batch, c.hidden_size,
                                   c.hc_low_rank, c.HcDim(), w.rows, w.cols,
                                   rows, kDecodeRows);
    };
    const bool full = route::HcDownMmqSpecial(w.rows, w.cols);
    const auto precision = family == W::kBfloat ? HIP_R_16BF : HIP_R_16F;
    const bool library =
        !format_.stable_projections &&
        (family == W::kHalf || family == W::kBfloat) &&
        !BlasLt::UsesOwnKernel(precision, w.rows, w.cols, c.hidden_size);
    const std::vector<BlasLt::Plan*>* descriptors = nullptr;
    if (library) {
      auto [entry, added] =
          cache->library.try_emplace({precision, w.rows, w.cols});
      if (added) {
        auto& plans = entry->second;
        plans.resize(std::size_t{max_pass_rows_} + 1);
        for (unsigned rows = 1; rows <= max_pass_rows_; ++rows) {
          std::string error;
          plans[rows] =
              blaslt_->FindPlan(precision, w.rows, rows, w.cols, &error);
          if (!plans[rows])
            throw std::runtime_error(error);
        }
      }
      descriptors = &entry->second;
    }
    const route::DenseGeometry geometry{family,
                                        format_.stable_projections,
                                        route::DenseF16Shape(w.rows, w.cols) &&
                                            w.cols <= model_->max_half_cols(),
                                        full,
                                        full ? kDecodeRows : chunk(64),
                                        full ? kDecodeRows : chunk(40),
                                        library};
    auto table = kernels;
    if (library)
      table[family == W::kBfloat ? "bgemm" : "hgemm"] =
          core::plan::FamilyKernel<DenseRun, &DenseRun::library_gemm>;
    const auto it = cache->layouts.try_emplace(geometry, geometry, table).first;
    const bool plain = !head && !w.exl3 && family != W::kQ8;
    const auto type = plain ? SmallType(w.type) : WeightType::kF32;
    std::array<Exl3DecodeKernels, 2> decode{};
    if (w.exl3)
      decode = {ResolveExl3Decode(w, exl3_, true),
                ResolveExl3Decode(w, exl3_side_, true)};
    const auto binding = BindTermWeight(slot);
    cache->weights.emplace(
        &slot,
        DensePrograms::Weight{
            &it->second, binding, ProjectionCall::Bind(!binding.parts.empty()),
            plain ? ResolvePlainPrefill(type, w.rows, w.cols) : nullptr,
            plain ? ResolveSmallGemm(type, format_.stable_projections)
                  : nullptr,
            family == W::kQ8 && geometry.half_gemm, decode, descriptors});
  };
  auto mixer = [&](const DeviceMixer& m) {
    for (const auto* w : {&m.down, &m.down_q8, &m.up, &m.inject})
      bind(*w, *w);
  };
  auto layer = [&](const DeviceLayer& l) {
    group({&l.attn_q, &l.attn_k, &l.attn_v});
    group({&l.attn_k, &l.attn_v});
    group({&l.ssm_qkv, &l.ssm_gate});
    group({&l.shexp_gate, &l.shexp_up});
    group({&l.indexer_q, &l.indexer_k});
    if (!l.shexp_up.empty()) {
      const auto& up = l.shexp_up;
      const auto& gate = l.shexp_gate;
      const auto& down = l.shexp_down;
      const bool group = gate.exl3 && up.exl3 && gate.cols == up.cols;
      const bool fused = up.type == GgmlType::kQ8_0 &&
                         gate.type == GgmlType::kQ8_0 && up.rows == gate.rows &&
                         up.cols == gate.cols;
      const bool packed = down.cols == up.rows && down.type == GgmlType::kQ8_0;
      const bool half = packed && route::DenseF16Shape(down.rows, down.cols) &&
                        down.cols <= model_->max_half_cols();
      const auto bindings =
          std::array{BindTermWeight(gate), BindTermWeight(up)};
      const bool terms =
          !bindings[0].parts.empty() || !bindings[1].parts.empty();
      cache->gated.try_emplace(
          &up, bindings,
          [=](unsigned key) {
            using R = GatedCall::Route;
            if (group && (key & 1))
              return R::kGroup;
            if (fused && !terms && !(key & 2) && (key & 4))
              return R::kFused;
            if (packed && (key & 2) && (key & 8)) {
              if (half)
                return R::kHalf;
              if (up.rows % 32 == 0)
                return R::kTiled;
            }
            return R::kPair;
          },
          [terms](auto r) { return GatedCall::Plan(r, terms); });
    }
    mixer(l.hc_attn);
    mixer(l.hc_ffn);
    mixer(l.nextn_head);
    for (const auto* w : {&l.ssm_in,
                          &l.ssm_qkv,
                          &l.ssm_gate,
                          &l.ssm_alpha_beta,
                          &l.ssm_out,
                          &l.attn_qkv,
                          &l.attn_q,
                          &l.attn_k,
                          &l.attn_v,
                          &l.attn_out,
                          &l.indexer_q,
                          &l.indexer_k,
                          &l.ple_key,
                          &l.ple_value,
                          &l.router,
                          &l.shexp_gate,
                          &l.shexp_up,
                          &l.shexp_down,
                          &l.nextn_fc_embedding,
                          &l.nextn_fc_hidden})
      bind(*w, *w);
    const auto in = cache->weights.find(&l.ssm_in);
    cache->mixer_half.push_back(
        !(ResidentTerms(l) & (route::kSsmInputTerms | route::kAlphaTerms)) &&
        l.linear && in != cache->weights.end() && in->second.half_route &&
        l.ssm_alpha_beta.type == GgmlType::kF16 &&
        l.ssm_alpha_beta.cols == l.ssm_in.cols);
  };
  for (const auto& l : model_->layers())
    layer(l);
  if (model_->has_mtp())
    layer(model_->mtp());
  mixer(model_->hc_head());
  bind(model_->output(), model_->output(), !model_->output_q6k().empty());
  draft_table_basis_ = model_->output();
  draft_table_basis_.rows = kMtpDraftExtraRows;
  if (model_->has_mtp()) {
    bind(draft_table_basis_, draft_table_basis_);
    // The Q4_K draft copy has its own operator. If it is released, Dense
    // consumes this prefix as a view of the original head.
    auto prefix = model_->output();
    prefix.rows = model_->draft_output().rows;
    bind(prefix, model_->draft_output());
  }
  if (packed_kv)
    bind(*packed_kv, *packed_kv);
  plans_.dense = std::move(cache);
}

bool Executor::RunDense(ProjectionLaunch launch, const DeviceTensor& w,
                        const Q8Input& q, float* out, std::string* error,
                        bool batch, bool terms) const {
  using namespace route;
  const auto& weight =
      lora_pass_.plans->dense->weights.at(launch.basis ? launch.basis : &w);
  if (q.data)
    launch.input.q8 = q.data;
  const auto rows = q.n;
  const unsigned key =
      MatrixRows(rows) * DenseMatrix | prefill_phase * DensePrefill |
      (batch && rows > kDecodeRows) * route::DenseBatch |
      (launch.stream == side_stream_) * DenseSide |
      bool(launch.input.half) * DenseHalf |
      bool(launch.input.tiled) * DenseTiled | bool(launch.input.q8) * DenseQ8 |
      (rows > 32 && rows <= 48) * DenseMid | (rows >= 64) * DenseLarge;
  const auto& p = (*weight.plans)[key];
  const auto family = p.layout.family;
  if (q.data && q.k != w.cols &&
      (family == DenseFamily::kVec || family == DenseFamily::kBatchVec)) {
    AssignError(error, "quantized input width mismatch");
    return false;
  }
  const std::array widths{rows, std::max(1U, scratch_rows_), kDecodeRows};
  const auto piece = widths[static_cast<unsigned>(p.layout.pieces)];
  if (diagnostics_active_ && prefill_phase && format_.exl3_weights &&
      family != DenseFamily::kExl3Prefill && family != DenseFamily::kHead)
    cycle_diagnostics_.prefill_plain_rows += rows;
  for (unsigned first = 0; first < rows; first += piece) {
    const auto& compressed = weight.decode[&launch.scratch == &exl3_side_];
    const auto decoder = compressed[launch.rotated_input && rows <= piece &&
                                    rows <= gufo::hip::kExl3FastRotatedRows];
    DenseRun run{*this,
                 launch,
                 w,
                 first ? q.x + std::size_t{first} * w.cols : q.x,
                 out + std::size_t{first} * w.rows,
                 std::min(piece, rows - first),
                 p.layout,
                 weight.plain,
                 weight.small,
                 decoder,
                 weight.library,
                 error};
    if (rows > piece)
      run.launch.rotated_input = nullptr;
    if (first && launch.input.half)
      run.launch.input.half += std::size_t{first} * w.cols;
    if (first && launch.input.q8)
      run.launch.input.q8 = static_cast<const std::uint8_t*>(launch.input.q8) +
                            qfn_mmq_q8_1_bytes(first, w.cols);
    if (!RunLayerPlan(p.launches, &run, error))
      return false;
  }
  return !terms ||
         ProjectionCall{*this, launch.stream, {&weight.binding, 1}, {out}, q.x,
                        rows,  error}
             .run(weight.terms);
}

bool Executor::DenseImpl(ProjectionLaunch launch, const DeviceTensor& w,
                         const Q8Input& q, float* out,
                         std::string* error) const {
  return RunDense(launch, w, q, out, error);
}

Executor::GatedRows Executor::GatedDense(
    ProjectionLaunch launch, const DeviceTensor& up, const DeviceTensor& gate,
    const float* x, float* out, std::uint32_t n_tokens,
    const DeviceTensor* down, std::string* error_msg, bool fused) const {
  const unsigned key =
      unsigned(prefill_phase) | unsigned(MatrixRows(n_tokens)) * 2 |
      unsigned(fused) * 4 | unsigned(down && n_tokens <= scratch_rows_) * 8;
  const auto& gated = lora_pass_.plans->dense->gated.at(&up);
  const auto& program = gated.plans[key];
  GatedCall call{*this, launch,   up,        gate,          x,
                 out,   n_tokens, error_msg, gated.bindings};
  return RunLayerPlan(program.launches, &call, error_msg) ? call.result
                                                          : GatedRows::kFailed;
}

void Executor::PrepareHalfInput(hipStream_t stream, const float* x,
                                std::uint32_t rows, std::uint32_t cols) const {
  NarrowActivations(x, s_.x_half, false, static_cast<std::size_t>(rows) * cols,
                    stream);
}

bool Executor::HalfOnlyMixer(const DeviceLayer& l,
                             std::uint32_t n_tokens) const {
  return WidePrefill(n_tokens) &&
         lora_pass_.plans->dense->mixer_half[LayerIndex(l)];
}

Executor::MixerRotate Executor::MixerRotateOf(const DeviceLayer& l) {
  if (l.linear)
    return {{&l.ssm_qkv, &l.ssm_gate}, l.ssm_in.empty() ? 2U : 0U};
  return {{&l.attn_q, &l.attn_k, &l.attn_v}, 3};
}

const float* Executor::NextMixerNorm(std::uint32_t il,
                                     bool residual_projected) const {
  const Config& c = config();
  if (il + 1 >= c.num_layers || residual_projected || c.IsPleLayer(il + 1))
    return nullptr;
  return model_->layers()[il + 1].hc_attn.norm.f32();
}

bool Executor::DenseF16Route(const DeviceTensor& w,
                             std::uint32_t n_tokens) const {
  return MatrixRows(n_tokens) &&
         lora_pass_.plans->dense->weights.at(&w).half_route;
}

std::pair<std::uint16_t*, std::size_t> Executor::Exl3DenseRotationSlab()
    const noexcept {
  // Main-stream dense work reuses the larger routed/decode FP16 slab.
  // Tiny batches still retain the decode slab (24 * widest K).
  auto* rotated = exl3_prefill_.input;
  std::size_t capacity = std::size_t{exl3_prefill_.max_assignments} *
                         std::max(config().hidden_size, config().expert_ff);
  if (exl3_.projection.fast_input_elements > capacity) {
    rotated = exl3_.projection.fast_input;
    capacity = exl3_.projection.fast_input_elements;
  }
  return {rotated, capacity};
}

Exl3InputSlabs Executor::CompileExl3Slabs(
    std::span<const DeviceTensor* const> consumers) const {
  if (exl3_.rotated_input == nullptr || consumers.empty() ||
      consumers.size() > gufo::hip::kExl3FastMaxGroup)
    return {};
  const auto* first = consumers.front()->exl3;
  Exl3InputSlabs slabs{};
  for (const auto* w : consumers) {
    const auto* l = w->exl3;
    if (l == nullptr || first == nullptr || w->experts != 1 ||
        w->output_begin != 0 || w->rows != l->n || w->cols != l->k ||
        !gufo::hip::Exl3FastSupported(*l) || l->k != first->k ||
        !(l->rate == first->rate) || l->codebook != first->codebook)
      return {};
    slabs.suh[slabs.count++] = l->suh;
  }
  if (std::size_t{slabs.count} * gufo::hip::kExl3FastRotatedRows * first->k >
      exl3_.rotated_input_elements)
    return {};
  slabs.out = exl3_.rotated_input;
  slabs.pass_rows = gufo::hip::Exl3FastPassRows(1);
  slabs.k = first->k;
  return slabs;
}

Exl3InputSlabs Executor::Exl3Slabs(
    std::span<const DeviceTensor* const> consumers, std::uint32_t rows) const {
  if (prefill_phase || !rows || rows > gufo::hip::kExl3FastRotatedRows ||
      consumers.empty())
    return {};
  const auto it = lora_pass_.plans->dense->groups.find(GroupOf(consumers));
  if (it == lora_pass_.plans->dense->groups.end())
    return {};
  auto slab = it->second->slab;
  slab.pass_rows = gufo::hip::Exl3FastPassRows(rows);
  return slab;
}

bool Executor::Exl3GroupImpl(std::initializer_list<const DeviceTensor*> weights,
                             std::initializer_list<float*> outputs,
                             const float* x, std::uint32_t rows,
                             std::string* error, std::size_t shape_basis_n,
                             const std::uint16_t* rotated) const {
  const auto& g = *lora_pass_.plans->dense->groups.at(GroupOf(weights));
  return RunDenseGroup(g, outputs, x, rows, error, nullptr, stream_, rotated,
                       prefill_phase, shape_basis_n);
}

bool Executor::Exl3FastGroup(
    std::initializer_list<const DeviceTensor*> weights) const {
  if (weights.size() > 3)
    return false;
  std::array<gufo::hip::Exl3FastTarget, 3> targets{};
  std::size_t count = 0;
  for (const auto* weight : weights) {
    if (weight->exl3 == nullptr)
      return false;
    targets[count++] = {weight->exl3, nullptr, weight->rows};
  }
  const auto& p = exl3_.projection;
  const gufo::hip::Exl3FastWorkspace ws{
      p.fast_input,         p.fast_input_elements, p.fast_counters,
      p.fast_counter_count, p.fast_down_input,     p.fast_down_input_elements};
  return gufo::hip::Exl3FastGroupSupported(
      std::span<const gufo::hip::Exl3FastTarget>(targets.data(), count), ws);
}

bool Executor::PlainDensePrefill(hipStream_t stream, const DeviceTensor& w,
                                 PlainPrefillLaunch gemm, const __half* x,
                                 float* out, unsigned rows,
                                 std::string* error) const {
  if (!gemm(w.data, x, out, rows, w.rows, w.cols, stream)) {
    AssignError(error, "plain half prefill GEMM failed");
    return false;
  }
  if (diagnostics_active_)
    cycle_diagnostics_.prefill_plain_half_rows += rows;
  return true;
}

bool Executor::DenseImpl(ProjectionLaunch launch, const DeviceTensor& w,
                         const float* x, float* out, std::uint32_t rows,
                         std::string* error) const {
  return RunDense(launch, w, {x, nullptr, rows, w.cols}, out, error);
}

bool Executor::SharedSlices(const DeviceTensor& a,
                            const DeviceTensor& b) const {
  const auto view = [](const DeviceTensor& w) {
    return w.output_begin != 0 || w.rows != w.exl3->n;
  };
  return !prefill_phase && a.exl3 != nullptr && a.exl3 == b.exl3 && view(a) &&
         view(b);
}

bool Executor::DenseSharedSlices(ProjectionLaunch launch, const DeviceTensor& a,
                                 float* out_a, const DeviceTensor& b,
                                 float* out_b, const float* x,
                                 std::uint32_t n_tokens,
                                 std::string* error_msg) const {
  try {
    const auto decode = lora_pass_.plans->dense->weights.at(&a)
                            .decode[&launch.scratch == &exl3_side_][0];
    const auto piece = std::max<std::uint32_t>(1, scratch_rows_);
    for (std::uint32_t first = 0; first < n_tokens; first += piece) {
      const auto count = std::min(piece, n_tokens - first);
      decode(a, x + std::size_t{first} * a.cols,
             out_a + std::size_t{first} * a.rows, count, launch.scratch,
             launch.stream, nullptr, &b, out_b + std::size_t{first} * b.rows);
    }
    const auto& group =
        *lora_pass_.plans->dense->groups.at(GroupOf(std::array{&b, &a}));
    return ProjectionCall{*this, launch.stream, group.bindings, {out_b, out_a},
                          x,     n_tokens,      error_msg}
        .run(group.terms);
  } catch (const std::exception& error) {
    AssignError(error_msg, error.what());
    return false;
  }
}

bool Executor::Dense(ProjectionLaunch launch, const DeviceTensor& w,
                     const Q8Input& q, float* out, std::string* error) const {
  return RunDense(launch, w, q, out, error, false, true);
}
bool Executor::Dense(ProjectionLaunch launch, const DeviceTensor& w,
                     const float* x, float* out, unsigned rows,
                     std::string* error) const {
  return Dense(launch, w, Q8Input{x, nullptr, rows, w.cols}, out, error);
}
bool Executor::Exl3DensePrefill(
    std::initializer_list<const DeviceTensor*> weights,
    std::initializer_list<float*> outputs, const float* x, unsigned rows,
    std::string* error, const Exl3DenseWorkspace* workspace, hipStream_t stream,
    const std::uint16_t* rotated, bool terms) const {
  const auto& group = *lora_pass_.plans->dense->groups.at(GroupOf(weights));
  return RunDenseGroup(group, outputs, x, rows, error, workspace, stream,
                       rotated, true, 0) &&
         (!terms || ProjectionCall{*this, stream ? stream : stream_,
                                   group.bindings, outputs, x, rows, error}
                        .run(group.terms));
}
bool Executor::Exl3Group(std::initializer_list<const DeviceTensor*> weights,
                         std::initializer_list<float*> outputs, const float* x,
                         unsigned rows, std::string* error, std::size_t basis,
                         const std::uint16_t* rotated) const {
  const auto& group = *lora_pass_.plans->dense->groups.at(GroupOf(weights));
  return RunDenseGroup(group, outputs, x, rows, error, nullptr, stream_,
                       rotated, prefill_phase, basis) &&
         ProjectionCall{*this, stream_, group.bindings, outputs, x, rows, error}
             .run(group.terms);
}

}  // namespace gufo::models::qwen4exp::rocm
