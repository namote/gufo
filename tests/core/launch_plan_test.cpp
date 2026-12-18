#include "src/core/text/launch_plan.hpp"

#include <stdexcept>

#include "src/core/adapt/add_term_plan.hpp"
#include "src/core/text/batch_rows.hpp"
#include "src/core/text/decoder_submission.hpp"
#include "src/families/decoder/operands.hpp"
#include "src/families/decoder/rounded_dense.hpp"
#include "src/families/decoder/trunk_plan.hpp"
#include "src/families/vision/block.hpp"
#include "src/families/vision/image_grid.hpp"
#include "src/kernels/rocm/kv/kvarn_shape.hpp"
#include "tests/support/launch_plan.hpp"

using namespace gufo::core;
using namespace gufo::core::plan;

namespace {
void CheckRoundedDenseBlock() {
  using namespace gufo::families::decoder;
  struct Projection {
    const void* weight;
    float* output;
    std::size_t rows;
  };
  struct Norm {
    struct {
      const float* weight;
      const float* get() const { return weight; }
    } values;
  };
  const struct {
    unsigned num_attention_heads = 4, num_key_value_heads = 2, head_dim = 8,
             hidden_size = 24, intermediate_size = 48;
  } config;
  float first = 0, next = 0;
  const RoundedDenseWeights<Norm> weights{
      .input_norm = {}, .q_norm = {}, .k_norm = {}, .post_norm = {{&first}}};
  std::string trace;
  RunRoundedDenseBlock<Projection>(
      config, weights, {}, 3, &next,
      [&](const auto& group, const void*, auto batch, auto width) {
        if (batch != 3 || width != 24 ||
            (group.size() == 3 && (group[0].rows != 32 || group[1].rows != 16 ||
                                   group[2].rows != 16)) ||
            (group.size() == 2 && (group[0].rows != 48 || group[1].rows != 48)))
          throw std::runtime_error("invalid rounded grouped projection");
        trace += group.size() == 3 ? 'Q' : 'G';
      },
      [&](const void*, const void*, float*, auto batch, auto width,
          auto inner) {
        if (batch != 3 || width != 24 || (inner != 32 && inner != 48))
          throw std::runtime_error("invalid rounded dense projection");
        trace += inner == 32 ? 'O' : 'D';
      },
      [&] { trace += 'A'; },
      [&](const float*, const float* norm) {
        trace += norm == &first ? 'P' : 'N';
      },
      [&](const float*, const float*, void*, auto elements) {
        if (elements != 3 * 48)
          throw std::runtime_error("invalid rounded SwiGLU extent");
        trace += 'S';
      });
  if (trace != "QAOPGSDN")
    throw std::runtime_error("invalid rounded dense block launch order");
}

void CheckVisionBlock() {
  using namespace gufo::families::vision;
  std::string trace;
  RunPreNormBlock(
      [](auto chunk) {
        chunk(0, 4);
        chunk(4, 2);
      },
      [&](Sublayer stage, int first, int) {
        trace += stage == Sublayer::Attention ? 'N' : 'F';
        trace += char('0' + first);
      },
      [&](int, int) { trace += 'Q'; }, [&] { trace += 'A'; },
      [&](int, int) { trace += 'P'; }, [&](int, int) { trace += 'M'; });
  if (trace != "N0QN4QAPF0MPF4M" ||
      FitPatchBudget<double>(1000U, 2000U, 32U, 524288) !=
          std::pair{512U, 1024U})
    throw std::runtime_error("invalid vision attention schedule or patch grid");
}

void CheckBatchRows() {
  std::array<int, 2> slots{};
  std::array<std::uint32_t, 2> offsets{};
  const auto session = [&](auto i) { return &slots[i]; };
  const auto rows = [](std::size_t i) { return i + 1; };
  const auto packed = BatchRows::Pack(2, 3, session, rows, offsets);
  if (packed.error != BatchRows::Error::None || packed.total != 3 ||
      packed.widest != 2 || offsets != std::array{0U, 1U} ||
      BatchRows::Pack(2, 2, session, rows).error !=
          BatchRows::Error::Capacity ||
      BatchRows::Pack(
          2, 3, [&](auto) { return &slots[0]; }, rows)
              .error != BatchRows::Error::Duplicate ||
      BatchRows::FitsContext(1, std::numeric_limits<std::size_t>::max(), 8))
    throw std::runtime_error("invalid packed session geometry");
}

void CheckSubmission() {
  struct Session : DecoderFrontier {
    unsigned position() const { return position_; }
    auto MutationEpoch() const { return mutation_epoch_; }
    const void* SubmissionOwner() const { return nullptr; }
    unsigned max_context() const { return 32; }
    bool SupportsTargetCheckpoint() const { return true; }
    bool CheckCancellation(std::string*) const { return true; }
  } sessions[3];
  using Request = LaneRequest<Session>;
  const std::array<std::int32_t, 5> values{};
  const auto tokens = std::span(values);
  const Request requests[] = {{&sessions[0], tokens, tokens.first(2)},
                              {&sessions[1], tokens.first(2), {}},
                              {&sessions[2], tokens.first(3), tokens.first(1)}};
  std::array<LaneRows, 3> lanes;
  const auto state = [](Session& s) -> DecoderFrontier& { return s; };
  for (const auto count : {1U, 3U}) {
    PassFrame frame{std::span(lanes).first(count)};
    if (frame.Bind(std::span(requests).first(count), 10, state) !=
            BatchRows::Error::None ||
        lanes[0].head_first() != 3 || lanes[0].output != 0 ||
        (count == 3 && (lanes[1].selected || lanes[2].first != 7 ||
                        lanes[2].head_first() != 9 || lanes[2].output != 2 ||
                        frame.outputs != 3)))
      throw std::runtime_error("selected head rows crossed a lane");
  }
  PassFrame frame{lanes};
  if (frame.Admit(std::span<const Request>(requests), {10, 2}, nullptr, 1,
                  nullptr) ||
      !frame.Admit(std::span<const Request>(requests), {10, 3}, nullptr, 1,
                   nullptr))
    throw std::runtime_error("valid scoring lanes rejected");
  DecoderFrontier checkpoint;
  checkpoint.RestorePosition(2);
  Request::Checkpoint boundary{&sessions[0], &checkpoint, 2};
  auto capture = requests[0];
  capture.checkpoint = &boundary;
  const auto visit = std::span<const Request>(&capture, 1);
  PassFrame prefill{std::span(lanes).first(1)};
  const SubmissionLimits checkpoint_limits{.rows = 10, .checkpoints = true};
  if (!prefill.Admit(visit, checkpoint_limits, nullptr, 1, nullptr) ||
      prefill.Admit(visit, {10}, nullptr, 1, nullptr))
    throw std::runtime_error("checkpoint admitted in the wrong pass");
  boundary.source = &sessions[1];
  if (prefill.Admit(visit, checkpoint_limits, nullptr, 1, nullptr))
    throw std::runtime_error("checkpoint accepted a different session");
  boundary.source = &sessions[0];
  boundary.prefix = 1;
  if (prefill.Admit(visit, checkpoint_limits, nullptr, 1, nullptr))
    throw std::runtime_error("checkpoint accepted a different frontier");
  unsigned pooled = 0;
  lanes[0].counter = {&pooled, 7};
  if (!frame.Arm(false) || frame.Arm(false))
    throw std::runtime_error("submission armed twice");

  // 0/1 cancels immediately before/after the input wait. Exercise both a
  // replayable prefix and a single eager window retaining the prefix operands.
  for (bool capture : {false, true})
    for (int cancel_at : {0, 1, 2}) {
      unsigned joins = 0, records = 0;
      int polls = 0;
      std::vector<unsigned> visits;
      auto receipt = PassReceipt<3>::Submit(
          frame, 4, 2, capture, [&] { return polls++ != cancel_at; },
          [&] {
            ++joins;
            return true;
          },
          [&](bool, auto&& work) {
            ++records;
            return work();
          },
          [&](unsigned first, unsigned end, unsigned window_end) {
            if (window_end != (capture ? end : 4U))
              throw std::runtime_error("wrong fusion boundary");
            for (; first < end; ++first)
              visits.push_back(first);
            return true;
          });
      const bool ok = cancel_at == 2;
      if (bool(receipt) != ok || joins != (cancel_at != 0) ||
          records != (ok && capture ? 2U : 1U) ||
          visits != (ok ? std::vector<unsigned>{0, 1, 2, 3}
                        : std::vector<unsigned>{0, 1}))
        throw std::runtime_error(
            "input cancellation submitted the wrong visits");
      for (const auto& session : sessions)
        if (session.position())
          throw std::runtime_error("unresolved lane published");
      if (ok && capture) {
        // Reusing submission scratch cannot redirect a receipt to a newer
        // epoch.
        sessions[2].RestorePosition(0);
        lanes[2].epoch = sessions[2].mutation_epoch_;
        if (std::move(*receipt).Resolve() || sessions[0].position() || pooled)
          throw std::runtime_error("stale pack partially published");
      } else if (ok) {
        if (!std::move(*receipt).Resolve() || std::move(*receipt).Resolve() ||
            sessions[0].position() != 5 || sessions[1].position() != 2 ||
            sessions[2].position() != 3 || pooled != 7)
          throw std::runtime_error("receipt lost its lane or resolved twice");
        pooled = 0;
        for (auto& session : sessions) {
          session.RestorePosition(0);
          session.BeginTarget(0);
        }
        for (auto& lane : lanes)
          lane.epoch = lane.state->mutation_epoch_;
      }
    }

  if (PassRows(4, 12, 12, 8, 4, 11, 16) != 12 ||
      PassRows(4, 12, 12, 8, 4, 11, 15) != 7 ||
      PassRows(3, 20, 12, 8, 4, 0, 0) != 5 ||
      PassRows(3, 12, 12, 8, 4, 0, 0, 6) != 5)
    throw std::runtime_error("checkpoint, output or alignment cut lost");
}

void CheckStateJournal() {
  struct Lane {
    unsigned position{}, saved{}, live{}, restores{};
    std::uint64_t epoch{};
  };
  StatePlanBuilder slots;
  slots.BeginWrite([](void* frame) {
    auto& lane = *static_cast<Lane*>(frame);
    lane.saved = lane.live;
    return true;
  });
  const StateOp restore = [](void* frame) {
    auto& lane = *static_cast<Lane*>(frame);
    lane.live = lane.saved;
    ++lane.restores;
    return true;
  };
  slots.Abort(restore);
  slots.Abort(restore);

  const SegmentRows a{0, 5, 2}, b{5, 3, 2};
  const std::array<unsigned, 8> updates{2, 3, 5, 7, 11, 13, 17, 19};
  for (unsigned fault = 0; fault != 4; ++fault) {
    for (auto keep : {1U, 2U, 3U, 5U}) {
      Lane target, cancelled;
      AppendReceipt a_write, b_write;
      a_write.Bind(target.position, target.epoch, a.count);
      b_write.Bind(cancelled.position, cancelled.epoch, b.count);
      if (!a_write.BeginWrite() || a_write.BeginWrite() ||
          !b_write.BeginWrite())
        throw std::runtime_error("lane armed with the wrong epoch");
      // Before base, first write, middle of the first segment, after hidden.
      const std::array<unsigned, 4> writes{0, 1, 2, b.count};
      const bool base = fault != 0 && slots.Prepare(&cancelled);
      for (unsigned i = 0; i < writes[fault]; ++i)
        cancelled.live += updates[b.first + i];
      const StateJournal journal{true, base, writes[fault] != 0, fault == 3};
      bool invalidated = false;
      const bool restored = journal.Resolve(
          [&] {
            return b_write.Resolve(0, [&](auto end) {
              return end == 0 && (!base || slots.Restore(&cancelled));
            });
          },
          [&] { invalidated = true; });
      const auto prefix = a.prefix(keep);
      const bool retained = a_write.Resolve(keep, [&](auto end) {
        for (unsigned segment = 0; segment <= prefix.segment; ++segment) {
          const auto count = segment == prefix.segment ? prefix.rows : a.width;
          for (unsigned row = 0; row < count; ++row)
            target.live += updates[a.offset(segment) + row];
        }
        return end == keep;
      });
      const std::array<unsigned, 5> expected{2, 5, 10, 17, 28};
      if (!retained || a_write.BeginWrite() ||
          (restored && b_write.BeginWrite()) ||
          a.offset(prefix.segment) + prefix.rows - 1 != keep - 1 ||
          target.position != keep || target.live != expected[keep - 1] ||
          cancelled.position || cancelled.restores != (base && fault != 3) ||
          (restored && cancelled.live) || restored == invalidated ||
          invalidated != (fault == 3))
        throw std::runtime_error("state journal affected another lane");
    }
  }

  Lane stale;
  AppendReceipt receipt;
  receipt.Bind(stale.position, stale.epoch, 1);
  if (!receipt.BeginWrite())
    throw std::runtime_error("valid state lease rejected");
  ++stale.epoch;
  if (receipt.Resolve(1, [&](auto) { return slots.Restore(&stale); }) ||
      stale.position || stale.restores)
    throw std::runtime_error("stale state lease executed a retain operation");
}

void CheckRaggedPrefixes() {
  DecoderFrontier a, b, c;
  a.RestorePosition(127);
  b.RestorePosition(255);
  c.RestorePosition(511);
  LaneRows lanes[] = {{&a, a.mutation_epoch_ + 1, 127, 0, 5, 0, 5},
                      {&b, b.mutation_epoch_ + 1, 255, 5, 3, 5, 3},
                      {&c, c.mutation_epoch_ + 1, 511, 8, 4, 8, 4}};
  PassFrame frame{lanes};
  using Receipt = PassReceipt<3>;
  if (!frame.Arm(false))
    throw std::runtime_error("could not arm packed verification");
  auto receipt = Receipt::Submit(frame, [] { return true; });
  if (!receipt)
    throw std::runtime_error("missing verification receipt");
  const Receipt::Prefix duplicate[] = {{&a, 2}, {&a, 1}};
  if (receipt->ResolvePrefixes(duplicate, [](auto) { return true; }))
    throw std::runtime_error("same lane retained twice");

  unsigned retained[3]{}, phase = 0;
  StatePlanBuilder slots;
  struct Window {
    std::span<const Receipt::Accepted> accepted;
    unsigned* retained;
    unsigned& phase;
  };
  slots.Retain([](void* data) {
    auto& window = *static_cast<Window*>(data);
    for (std::size_t i = 0; i < window.accepted.size(); ++i) {
      const auto [rows, keep] = window.accepted[i];
      if (keep)
        window.retained[i] = rows->first + keep - 1;
    }
    return window.phase++ == 0;
  });
  slots.Retain(
      [](void* data) { return static_cast<Window*>(data)->phase++ == 1; });
  const Receipt::Prefix decisions[] = {{&a, 2}, {&b, 0}, {&c, 3}};
  if (!receipt->ResolvePrefixes(decisions,
                                [&](auto accepted) {
                                  Window window{accepted, retained, phase};
                                  return slots.Keep(&window);
                                }) ||
      phase != 2 || retained[0] != 1 || retained[1] != 0 || retained[2] != 10 ||
      a.position_ != 129 || b.position_ != 255 || c.position_ != 514 ||
      !receipt->empty() ||
      receipt->ResolvePrefixes(decisions, [](auto) { return true; }))
    throw std::runtime_error("verification kept the wrong packed prefix");
}

void CheckTrunkProgram() {
  using namespace gufo::families::decoder;
  // The interval rule: layer i is attention iff i % interval == interval - 1.
  for (unsigned interval : {0U, 1U, 4U}) {
    const auto kinds = IntervalLayers(9, interval, FeedForward::Experts);
    for (unsigned i = 0; i < 10; ++i) {
      const bool attention = i < 9 && interval && i % interval == interval - 1;
      const unsigned before = interval ? std::min(i, 9U) / interval : 0;
      if (kinds.FullAttention(i) != attention ||
          kinds.Recurrent(i) != (i < 9 && !attention) ||
          kinds.AttentionBefore(i) != before ||
          kinds.RecurrentBefore(i) != std::min(i, 9U) - before ||
          (i < 9 && kinds.kinds[i].feed != FeedForward::Experts))
        throw std::runtime_error("interval layer kinds changed");
    }
  }
  const Definition decoder{Residual::Add,
                           IntervalLayers(6, 2, FeedForward::Dense)};
  auto graph = TrunkPlan(decoder);
  graph.input_visit = 3;
  const Buffer residual{"residual"};
  if (graph.graph.launches.front().writes.front() != residual ||
      graph.graph.launches[1].reads.back() != residual)
    throw std::runtime_error("dense residual dependency lost");
  const Definition hc{Residual::HyperConnection,
                      IntervalLayers(2, 2, FeedForward::Experts)};
  const auto score = TrunkPlan<FeedOutput::Deferred>(hc);
  const Buffer pending{"expert output"};
  if (score.graph.launches[1].writes != std::vector{pending} ||
      score.graph.launches[2].reads.back() != pending ||
      score.graph.outputs.back() != pending)
    throw std::runtime_error("packed scoring lost its delayed expert rows");
  struct Trace {
    std::vector<unsigned> slots, layers;
    bool mix(const BoundLaunch& op) {
      layers.push_back(op.reads.front().index);
      return true;
    }
    void feed(const BoundLaunch& op) { layers.push_back(10 + op.layer); }
    bool place(const BoundLaunch& op) {
      slots.push_back(op.reads.back().index);
      return slots.size() < 4;
    }
  } trace;
  const BlockProgram program(
      std::move(graph),
      {{"recurrent", {FamilyKernel<&Trace::mix>, FamilyKernel<&Trace::place>}},
       {"attention", {FamilyKernel<&Trace::mix>, FamilyKernel<&Trace::place>}},
       {"feed forward", FamilyKernel<&Trace::feed>}});
  if (program.visits() != 6 || program.input_visit() != 3 ||
      program.PlaceState(&trace) ||
      trace.slots != std::vector<unsigned>{0, 1, 2, 3})
    throw std::runtime_error(
        "state placement used the wrong visit or ignored a failure");
  for (auto [first, end] :
       {std::pair{0U, 3U}, std::pair{3U, 3U}, std::pair{3U, 6U}})
    if (!ExecutePlan(program.Segment(first, end), &trace))
      throw std::runtime_error("trunk segment rejected");
  if (trace.layers !=
      std::vector<unsigned>{0, 10, 1, 11, 2, 12, 3, 13, 4, 14, 5, 15})
    throw std::runtime_error(
        "trunk segment lost a visit or selected the wrong weights");
  try {
    (void)program.Segment(0, 7);
  } catch (const std::out_of_range&) {
    return;
  }
  throw std::runtime_error("trunk segment exceeded the prepared visits");
}

// Four visits alternate between two state families. Snapshots put both
// recurrent regions first, and a prefix commit submits each family once.
void CheckPrefixState() {
  using namespace gufo::families::decoder;
  const Definition decoder{Residual::Add,
                           IntervalLayers(4, 2, FeedForward::Dense)};
  struct Frame {
    std::vector<unsigned> visited;
    unsigned boundary{};
    bool fail{}, invalid{};
    bool InvalidPrefix() { throw std::out_of_range("prefix"); }
    bool Prepare() { return true; }
    void Protect(unsigned position) { boundary = position; }
    bool Finish() const { return true; }
    void Invalidate() { invalid = true; }
    void Region(const BoundLaunch& op) { visited.push_back(op.layer); }
  } frame;
  const auto region = FamilyKernel<&Frame::Region>;
  const BlockBinding launch{region};
  BlockTable bindings{
      {"attention", launch}, {"recurrent", launch}, {"feed forward", launch}};
  bindings.at("recurrent").state = {0, region, [](void* p) {
                                      auto& frame = *static_cast<Frame*>(p);
                                      frame.visited.push_back(10);
                                      return !frame.fail;
                                    }};
  bindings.at("attention").state = {
      1, region, [](void* p) {
        static_cast<Frame*>(p)->visited.push_back(11);
        return true;
      }};
  BlockProgram program{TrunkPlan(decoder), bindings};
  if (!program.VisitRegions(&frame) ||
      frame.visited != std::vector<unsigned>{0, 2, 1, 3})
    throw std::runtime_error("snapshot wire order changed");
  for (bool fail : {false, true}) {
    frame = {};
    frame.fail = fail;
    DecoderFrontier cursor;
    cursor.RestorePosition(4);
    cursor.BeginTarget(3);
    cursor.position_ += 3;
    if (cursor.CommitPrefix(program, 2, frame) == fail ||
        frame.invalid != fail || frame.boundary != 6 || cursor.spec_tokens_ ||
        cursor.position_ != (fail ? 7U : 6U) ||
        frame.visited !=
            (fail ? std::vector<unsigned>{10} : std::vector<unsigned>{10, 11}))
      throw std::runtime_error(
          "invalid partial commit or publication after a failed slot");

    frame = {};
    frame.fail = fail;
    cursor.RestorePosition(4);
    if (!cursor.ResolvePending(program, frame) || !frame.visited.empty())
      throw std::runtime_error("empty frontier ran retain operations");
    cursor.BeginTarget(3);
    cursor.position_ += 3;
    const auto epoch = cursor.mutation_epoch_;
    if (cursor.ResolvePending(program, frame) == fail ||
        frame.invalid != fail || cursor.spec_tokens_ || cursor.position_ != 7 ||
        cursor.mutation_epoch_ != epoch || frame.boundary ||
        frame.visited !=
            (fail ? std::vector<unsigned>{10} : std::vector<unsigned>{10, 11}))
      throw std::runtime_error("pending keep changed the submitted frontier");
  }
  // A cancelled packed row can have pending slot state without a published
  // position. Accepting the full prefix must not publish that cancelled row.
  frame = {};
  DecoderFrontier cancelled;
  cancelled.RestorePosition(4);
  cancelled.BeginTarget(3);
  if (!cancelled.CommitPrefix(program, 3, frame) || cancelled.position_ != 4 ||
      cancelled.spec_tokens_ || frame.boundary)
    throw std::runtime_error("full commit advanced an unpublished position");
}

void CheckDecoderOperands() {
  using namespace gufo::families::decoder;
  float storage[64]{};
  std::int32_t ids[16]{};
  AttentionOperands attn{storage, storage + 1, nullptr, storage + 2,
                         storage + 3};
  const auto row = attn.Rows(2, 6, 3, 11);
  if (row.q != storage + 12 || row.k != storage + 7 || row.v ||
      row.gate != storage + 24 || row.out != storage + 15)
    throw std::runtime_error(
        "attention slice confused query, KV or packed gate stride");
  ExpertOperands experts{storage, ids, nullptr, storage + 1, storage + 2};
  const auto chunk = experts.Rows(2, 5, 3);
  if (chunk.input != storage + 10 || chunk.ids != ids + 6 || chunk.weights ||
      chunk.combined != storage + 11 || chunk.routed != storage + 32)
    throw std::runtime_error("expert slice confused token and assignment rows");
  struct State {
    float *packed, *qkv, *gate;
  } state{storage, storage + 21, storage + 30};
  for (bool packed : {false, true}) {
    const auto inputs = RecurrentInputs<State>::Select(
        packed, &State::packed, &State::qkv, &State::gate, 13, 5, 7);
    const auto [qkv, gate] = inputs.Bind(state);
    if (qkv != (packed ? storage : storage + 21) ||
        gate != (packed ? storage + 5 : storage + 30) ||
        inputs.columns.first_stride != (packed ? 13u : 5u) ||
        inputs.columns.second_stride != (packed ? 13u : 7u))
      throw std::runtime_error(
          "recurrent input lost its packed offset or separate strides");
  }
}

void CheckTermOperands() {
  using namespace gufo::adapt;
  struct Binding {
    unsigned matrix, input;
  };
  constexpr Binding bindings[]{{3, 0}, {3, 0}, {4, 1}};
  const std::span<const Binding> all{bindings};
  const auto same_input = [](Binding a, Binding b) {
    return a.input == b.input;
  };
  const auto first = FirstTermGroup(all, 1, same_input);
  const auto next = FirstTermGroup(all.subspan(first.size()), 1, same_input);
  if (first.size() != 1 || next.size() != 1 ||
      first[0].matrix != next[0].matrix || first.data() != bindings ||
      next.data() != bindings + 1 ||
      FirstTermGroup(all, 3, same_input).size() != 2)
    throw std::runtime_error(
        "repeated matrix slices exceeded the projection workspace");

  // The pass starts at token 4 and emits two assignment rows per token.
  // Its final session is clipped while its middle session has no adapter.
  const int a = 7, b = 13;
  struct Span {
    unsigned end_row;
    const int* words;
  };
  const Span tables[]{{2, &b}, {5, &a}, {7, nullptr}, {20, &b}};
  std::array<Span, 3> scratch{};
  const auto row_at = [&](unsigned i) {
    return Span{TermEndRow(tables[i].end_row, 4, 9, 2), tables[i].words};
  };
  auto packed =
      PackTermRows(std::span<Span>(scratch), std::size(tables), row_at);
  if (!packed || packed->size() != 3 || packed->front().words != &a ||
      (*packed)[1].words != nullptr || packed->back().words != &b ||
      PackTermRows(std::span(scratch).first(2), std::size(tables), row_at))
    throw std::runtime_error(
        "term descriptors exceed or ignore the loaded buffer");
  std::array<const int*, 9> rows{};
  unsigned begin = 0;
  for (auto span : tables) {
    const auto end = TermEndRow(span.end_row, 4, rows.size(), 2);
    std::fill(rows.begin() + begin, rows.begin() + end, span.words);
    begin = end;
  }
  const decltype(rows) expected{&a,      &a, nullptr, nullptr, nullptr,
                                nullptr, &b, &b,      &b};
  if (rows != expected || TermEndRow(~0U, 3, 7, 8) != 7)
    throw std::runtime_error(
        "projection spans assigned another session's rows");
}
}  // namespace

// The latent MoE shape: experts read only the shortcut, the shared expert
// the mix, and the up projection both.
void CheckSplitReady() {
  const Buffer sc{"shortcut"}, mix{"mix"}, logits{"router"}, latent{"latent"},
      sum{"latent_sum"}, shared{"shared"}, out{"out"}, tmp{"scratch"};
  const std::vector<Launch> plan{
      {"router", {}, {sc}, {logits}},
      {"shared", {}, {mix}, {shared}},
      {"down", {}, {sc, logits}, {latent}},
      {"norm", {}, {latent}, {sum}},
      {"up", {}, {sum, shared}, {out}},
      // Reads a ready buffer, but a launch left behind wrote it.
      {"late", {}, {out}, {tmp}},
      // Would overwrite what a launch left behind reads.
      {"clobber", {}, {sc}, {mix}},
      {"tail", {}, {sc}, {tmp}}};
  const auto [early, rest] = SplitReady<Launch>(plan, std::vector<Buffer>{sc});
  const auto names = [](const std::vector<Launch>& ops) {
    std::string s;
    for (const auto& op : ops)
      s += std::string(op.kernel) + ' ';
    return s;
  };
  if (names(early) != "router down norm " ||
      names(rest) != "shared up late clobber tail ")
    throw std::runtime_error("SplitReady: " + names(early) + "| " +
                             names(rest));
  auto side = plan;
  side[0].lane = Lane::kSide;
  if (!SplitReady<Launch>(side, std::vector<Buffer>{sc}).first.empty())
    throw std::runtime_error("SplitReady takes no side launch or its users");
}

int main() {
  CheckSplitReady();
  CheckRoundedDenseBlock();
  CheckVisionBlock();
  CheckBatchRows();
  CheckSubmission();
  CheckRaggedPrefixes();
  CheckStateJournal();
  CheckTrunkProgram();
  CheckPrefixState();
  CheckTermOperands();
  CheckDecoderOperands();
  const Buffer x{"x"}, rotated{"rotated"}, packed{"packed", 0, Format::kBytes};
  const Shape shape{2, gufo::hip::KvarnTileWidth(4)};
  LaunchList graph{{x},
                   {packed},
                   {{"rotate", shape, {x}, {rotated}},
                    {"pack", shape, {rotated}, {packed}}}};
  const std::string_view pair[]{"rotate", "pack"};
  const Rewrite rules[]{
      {pair, [](std::span<const Launch> ops) -> std::optional<Launch> {
         if (!gufo::hip::KvarnSupportsHeadDim(ops[0].shape.cols) ||
             ops[0].shape.cols != ops[1].shape.cols ||
             ops[0].shape.rows != ops[1].shape.rows ||
             ops[0].writes != ops[1].reads)
           return {};
         return Launch{"rotate_pack", ops[0].shape, ops[0].reads,
                       ops[1].writes};
       }}};
  {
    using namespace gufo::adapt;
    const Buffer y{"output"};
    LaunchList terms{{x, y}, {y}, {}};
    AppendAddTerm(terms, AddTerm::kLora,
                  {"group", Shape::PassRows(), {x, y}, {y}});
    AppendAddTerm(terms, AddTerm::kAbliteration,
                  {"remove", Shape::PassRows(), {y}, {y}});
    AppendAddTerm(terms, AddTerm::kSteering,
                  {"steer", Shape::PassRows(), {y}, {y}});
    const std::array<std::string_view, 3> ops{"group", "remove", "steer"};
    const auto kernels = gufo::test::KernelTableFor(ops);
    const auto bound = BuildPlan(terms, kernels);
    std::vector<std::size_t> trace;
    if (!RunAddTerm(bound, &trace) ||
        trace != std::vector<std::size_t>{0, 1, 2})
      throw std::runtime_error("wrong row term order");
    for (unsigned i = 0; i < bound.size(); ++i)
      if (bound[i].reads.back() != Buffer{"term_settings", i, Format::kBytes})
        throw std::runtime_error("missing term descriptor");
    struct Row {
      int scale, output;
    } row{};
    auto kernel = [](void* context, const BoundLaunch&) {
      auto& r = *static_cast<Row*>(context);
      r.output += r.scale;
      return true;
    };
    auto installed = BindAddTerm(true, AddTerm::kLora, kernel);
    for (int scale : {0, 2, -1}) {
      row.scale = scale;
      RunAddTerm(installed, &row);
    }
    RunAddTerm(BindAddTerm(false, AddTerm::kLora, kernel), &row);
    if (row.output != 1)
      throw std::runtime_error(
          "bound term did not follow the session descriptor");
  }
  Capacities cap{2, 2, 100};
  PassShape pass{PassKind::kPrefill, 2, 1, 10};
  constexpr std::array<std::string_view, 5> names{
      "rotate", "pack", "rotate_pack", "observer", "replace"};
  auto kernels = gufo::test::KernelTableFor(names);
  auto check = [&](std::initializer_list<std::string_view> expected) {
    const auto plan = BuildPlan(graph, cap, pass, kernels, rules);
    if (!std::ranges::equal(plan, expected, {}, &BoundLaunch::kernel,
                            [&](auto name) { return kernels.at(name); }) ||
        plan.front().reads != graph.launches.front().reads ||
        plan.front().shape.rows != shape.rows ||
        (plan.front().kernel == kernels.at("rotate_pack") &&
         plan.front().writes != graph.launches[1].writes))
      throw std::runtime_error("unexpected launch plan");
  };
  check({"rotate_pack"});
  for (auto& op : graph.launches)
    --op.shape.cols;
  check({"rotate", "pack"});
  for (auto& op : graph.launches)
    ++op.shape.cols;
  graph.outputs.push_back(rotated);
  check({"rotate", "pack"});
  graph.outputs.pop_back();
  graph.launches.push_back({"observer", {2}, {rotated}, {}});
  check({"rotate", "pack", "observer"});
  graph.launches.insert(graph.launches.begin() + 2,
                        {"replace", {2}, {x}, {rotated}});
  check({"rotate_pack", "replace", "observer"});
  graph.launches.back().reads.front().format = Format::kBF16;
  auto rejects = [&] {
    try {
      (void)BuildPlan(graph, cap, pass, kernels, rules);
    } catch (const std::invalid_argument&) {
      return;
    }
    throw std::runtime_error("invalid plan accepted");
  };
  rejects();
  graph.launches.resize(2);
  graph.inputs.clear();
  rejects();
  graph.inputs = {x, {"x", 0, Format::kBF16}};
  rejects();
  graph.inputs = {x};
  graph.launches[0].writes.insert(graph.launches[0].writes.begin(),
                                  {"rotated", 0, Format::kBF16});
  rejects();
  graph.launches[0].writes = {rotated};
  pass = {PassKind::kVerify, 4, 1, 10};
  rejects();
  pass = {PassKind::kDecode, 3, 3, 10};
  rejects();

  pass = {PassKind::kPrefill, 2, 1, 10};
  graph.launches[0].shape.rows = 0;
  rejects();
  graph.launches[0].shape = Shape::PassRows(128, 1, 2);
  const auto fragment = BuildPlan(graph, kernels);
  if (!fragment.front().shape.from_pass || fragment.front().shape.range != 2)
    throw std::runtime_error("lost pass-relative row range");
  graph.launches[0].shape.rows = 2;
  rejects();
  graph.launches[0].shape = shape;

  // Rewrites keep the lane and join. A main consumer needs an explicit
  // join even when linear launch order happens to put its producer first.
  const auto side = Lane::kSide;
  graph.launches[0].lane = side;
  rejects();
  graph.launches[1].join_before = true;
  check({"rotate", "pack"});
  graph.launches[1].lane = side;
  rejects();
  graph.launches[1].join_before = false;
  rejects();
  graph.launches.push_back({"observer", shape, {x}, {}, 0, Lane::kMain});
  graph.launches.push_back(
      {"replace", shape, {packed}, {x}, 0, Lane::kMain, true});
  check({"rotate_pack", "observer", "replace"});
  graph.launches[2].writes = {x};  // side reads x
  rejects();
  graph.launches[2].writes = {packed};  // side writes packed
  rejects();
  graph.launches[2].writes.clear();

  const auto bound = BuildPlan(graph, cap, pass, kernels, rules);
  kernels.erase("rotate_pack");
  rejects();
  kernels["rotate_pack"] = nullptr;
  rejects();
  kernels.clear();
  std::vector<std::size_t> trace;
  for (int pass_index = 0; pass_index < 2; ++pass_index) {
    trace.clear();
    ExecutePlan(
        bound, &trace,
        [&] {
          trace.push_back(5);
          return true;
        },
        [&] {
          trace.push_back(6);
          return true;
        });
    if (trace != std::vector<std::size_t>{5, 2, 3, 6, 4})
      throw std::runtime_error("unexpected fork, launch or join");
  }

  // Failure before the join still drains the side lane; a failing join
  // itself is issued exactly once.
  auto failing = bound;
  failing[1].kernel = [](void*, const BoundLaunch&) -> bool {
    throw std::domain_error("kernel");
  };
  std::size_t joins = 0;
  try {
    ExecutePlan(
        failing, &trace, [] { return true; },
        [&] {
          ++joins;
          return true;
        });
    throw std::runtime_error("kernel failure was suppressed");
  } catch (const std::domain_error&) {
  }
  if (joins != 1)
    throw std::runtime_error("side lane not drained");
  joins = 0;
  try {
    ExecutePlan(
        bound, &trace, [] { return true; },
        [&]() -> bool {
          ++joins;
          throw std::domain_error("join");
        });
    throw std::runtime_error("join failure was suppressed");
  } catch (const std::domain_error&) {
  }
  if (joins != 1)
    throw std::runtime_error("double join");

  // A bound buffer and tile survive side overlap. Rejecting a launch or
  // fork prevents the consumer from reading the unwritten rows.
  struct Frame {
    int value{};
    bool accepted{};
  } frame;
  const KernelTable families{{"side_write",
                              [](void* ctx, const BoundLaunch& op) {
                                static_cast<Frame*>(ctx)->value +=
                                    op.shape.first_row;
                                return true;
                              }},
                             {"main_work",
                              [](void* ctx, const BoundLaunch&) {
                                return static_cast<Frame*>(ctx)->accepted;
                              }},
                             {"consume", [](void* ctx, const BoundLaunch&) {
                                static_cast<Frame*>(ctx)->value *= 2;
                                return true;
                              }}};
  const LaunchList sequence{
      {x},
      {packed},
      {{"side_write", {1, 1, 1, 3}, {x}, {packed}, 0, Lane::kSide},
       {"main_work", {1}, {x}, {}},
       {"consume", {1}, {packed}, {packed}, 0, Lane::kMain, true}}};
  const auto steps = BuildPlan(sequence, cap, pass, families);
  for (bool fork_ok : {false, true}) {
    joins = 0;
    if (ExecutePlan(
            steps, &frame, [&] { return fork_ok; },
            [&] {
              ++joins;
              return true;
            }) ||
        joins != static_cast<unsigned>(fork_ok) ||
        frame.value != (fork_ok ? 3 : 0))
      throw std::runtime_error("failed bound step ran its consumer");
  }
  frame.accepted = true;
  if (!ExecutePlan(
          steps, &frame, [] { return true; }, [] { return true; }) ||
      frame.value != 12)
    throw std::runtime_error("bound step lost its tile or buffer");

  auto repeated_fork = sequence;
  auto extra_side = repeated_fork.launches[0];
  extra_side.fork_before = true;
  repeated_fork.launches.insert(repeated_fork.launches.begin() + 2, extra_side);
  const auto refork = BuildPlan(repeated_fork, cap, pass, families);
  unsigned forks = 0;
  joins = 0;
  frame.value = 0;
  if (ExecutePlan(
          refork, &frame, [&] { return ++forks == 1; },
          [&] {
            ++joins;
            return true;
          }) ||
      forks != 2 || joins != 1 || frame.value != 3)
    throw std::runtime_error("refork did not drain the open side lane");
}
