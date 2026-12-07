#include "src/models/inkling2/dspark.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string_view>
#include <vector>

#include "src/core/hip/device_buffer.hpp"
#include "src/core/hip/host_allocations.hpp"
#include "src/core/hip/weight_upload.hpp"
#include "src/core/speculative/draft_vocabulary.hpp"
#include "src/core/text/block_program.hpp"
#include "src/core/text/capacities.hpp"
#include "src/core/weights/encoding.hpp"
#include "src/core/weights/gguf_binder.hpp"
#include "src/families/decoder/definition.hpp"
#include "src/families/decoder/operands.hpp"
#include "src/families/decoder/projection.hpp"
#include "src/families/decoder/workspace.hpp"
#include "src/models/inkling2/dspark_injection.hpp"
#include "src/models/inkling2/dspark_layout.hpp"
#include "src/models/inkling2/dspark_proposal_plan.hpp"
#include "src/models/inkling2/hip/dspark.hpp"
#include "src/models/inkling2/hip/fast_bf16.hpp"
#include "src/models/inkling2/hip/kernels.hpp"

namespace gufo::models::inkling2 {
namespace fs = fast;
namespace {

void Check(hipError_t e, const char* what) {
  if (e != hipSuccess)
    throw std::runtime_error(std::string("inkling2 dspark: ") + what + ": " +
                             hipGetErrorString(e));
}

using core::GgmlType;
using core::GgufReader;
using core::GgufTensorInfo;

constexpr int kE = dsp::kEmbd;

const GgufTensorInfo& RequireDraftTensor(core::weights::GgufBinder& binder,
                                         const std::string& error,
                                         std::string_view name, GgmlType type,
                                         uint64_t count, uint64_t columns = 0) {
  const auto accepts = [type](GgmlType stored) { return type == stored; };
  const std::array dims{columns, columns ? count / columns : 0};
  const auto* tensor = columns ? binder.Find(name, dims, accepts)
                               : binder.FindElements(name, count, accepts);
  if (!tensor || (columns && count % columns))
    throw std::runtime_error(error.empty() ? "invalid drafter matrix shape " +
                                                 std::string(name)
                                           : error);
  return *tensor;
}
}  // namespace

struct Drafter::Impl {
  using Buffer = core::hip::DeviceBuffer<>;
  std::vector<Buffer> storage;
  Target target{};
  DraftSpec spec{};
  int head_rows{};
  std::array<DraftLayerWeights, kDraftLayers> layer{};
  const float *mask = nullptr, *out_norm = nullptr, *markov_norm = nullptr,
              *bj = nullptr;
  const uint16_t *w1 = nullptr, *wj = nullptr;
  float alpha[4][4]{};
  // Layer matrices BF16 (exact BF16 kernels on F32 activations, BF16 Markov
  // table) rather than Q8_0; the target's head BF16 (read through head_ids)
  // rather than Q8_0 (gathered into `head`).
  bool bf16 = false;
  bool head_bf16 = false;
  // Vocabulary rows of (W_U W_o), in either BF16 or signed per-row Q8.
  uint16_t* score_bf16{};
  int8_t* score_q8{};
  float *score_scale{}, *score_bias{}, *base{};
  float *o32{}, *a32{};
  float *x{}, *h{}, *q{}, *k{}, *v{}, *y{}, *g{}, *u{}, *logits{}, *state{},
      *joint{}, *ws{}, *wsa{}, *mix{}, *d_conf{};
  void* head = nullptr;
  int* head_ids = nullptr;
  _Float16 *h16, *o16, *a16, *mix16;
  void* qa = nullptr;
  float* qs = nullptr;
  float* ikv;  // injection K | V [n][2048]
  int *d_anchor, *d_pos, *d_prev, *d_tokens;
  // pinned host staging: [anchor, pos] in, tokens and confidences out
  // (hip::HostAllocations: long-term pinned, else hipHostMalloc; used only
  // through hipMemcpyAsync)
  ::gufo::hip::HostAllocations host_pinned;
  int* h_in = nullptr;
  int proposal_capacity = 0;
  int* h_tokens = nullptr;
  float* h_conf = nullptr;
  static constexpr int kMaxInject = 2048;

  template<class T>
  T* Reserve(size_t elements) {
    if (elements > SIZE_MAX / sizeof(T))
      throw std::overflow_error("DSpark allocation size");
    return storage.emplace_back(elements * sizeof(T)).template As<T>();
  }
  template<class T>
  T* Copy(std::span<const T> host) {
    T* dst = Reserve<T>(host.size());
    Check(::gufo::hip::WeightUpload::CopyHost(dst, host.data(),
                                              host.size_bytes()),
          "upload");
    return dst;
  }
  ~Impl() {
    // Proposal readbacks and injection passes may still use session buffers.
    (void)hipDeviceSynchronize();
  }
  // QKV has three destinations, gate/up two, and each writer one. The same
  // resident bindings feed the BF16 and Q8_0 group kernels.
  struct ProjectionGroup {
    const void* w[3];
    int m[3];
    float* y[3];
    int count, k;
    const float* f32;
    const _Float16* f16;
  };
  std::array<std::array<ProjectionGroup,
                        static_cast<unsigned>(dsp::Projection::Count)>,
             std::tuple_size_v<decltype(layer)>>
      proposal_groups;
  struct Proposal {
    Impl& I;
    hipStream_t s;
    std::span<Request> req;
    const HeadDelta& delta;
    const int S = static_cast<int>(req.size()), nrows = B * S;
    static constexpr int B = dsp::kBlock;
    const int R = I.head_rows;
    std::array<int, dsp::kHeadSessions> last_depth{};
    dsp::LrBatch lr{};
    int depth = 0;
    using Op = core::plan::BoundLaunch;
    void embed() {
      for (int g = 0; g < S; ++g) {
        const auto offset = std::size_t(g) * B * I.spec.hidden;
        dsp::Embed(s, I.target.token_embd, I.target.token_embd_type,
                   I.target.token_embd_norm, I.d_anchor + g, I.mask,
                   I.layer[0].attn_norm, I.x + offset, I.h + offset,
                   I.h16 + offset, I.spec.eps);
      }
    }
    template<bool Bf>
    void project(const Op& op) {
      const auto& g = I.proposal_groups[op.layer][op.shape.range];
      if constexpr (Bf)
        I.Bf16(s, g.count, g.w, g.m, g.y, g.k, g.f32, g.k, nrows);
      else
        dsp::Gemv8N(s, g.count, g.w, g.m, g.k, g.f16, g.y, nrows, I.qa, I.qs);
    }
    families::decoder::AttentionOperands attention_rows(const Op& op) const {
      const families::decoder::AttentionOperands ports{I.q, I.k, I.v, nullptr,
                                                       I.o32};
      return ports.Rows(std::size_t(op.shape.range) * B, I.spec.QueryWidth(),
                        I.spec.KvWidth(), 0);
    }
    void qk(const Op& op) {
      const auto row = attention_rows(op);
      const auto& L = I.layer[op.layer];
      dsp::QkNormRope(s, row.q, row.k, L.q_norm, L.k_norm,
                      I.d_pos + op.shape.range, I.spec.theta, I.spec.eps);
    }
    template<bool Bf>
    void attention(const Op& op) {
      const auto g = op.shape.range;
      const auto row = std::size_t(g) * B;
      const auto& st = *req[g].st;
      const auto l = op.layer;
      dsp::AttnArgs a{};
      const auto ports = attention_rows(op);
      a.q = ports.q;
      a.k = ports.k;
      a.v = ports.v;
      a.kc = static_cast<const _Float16*>(st.k[l]);
      a.vc = static_cast<const _Float16*>(st.v[l]);
      a.cap = static_cast<int>(st.cap[l]);
      a.pos = I.d_pos + g;
      a.window = WindowLayer(l) ? static_cast<int>(kWindow) : 0;
      a.first = static_cast<int>(st.first);
      a.ws = I.wsa;
      if constexpr (Bf)
        a.out = ports.out;
      else
        a.out16 = I.o16 + row * I.spec.QueryWidth();
      dsp::Attn(s, a, static_cast<unsigned>(req[g].pos));
    }
    template<bool Next>
    void norm(const Op& op) {
      const auto l = op.layer;
      const auto* gamma =
          Next
              ? (l + 1 < I.layer.size() ? I.layer[l + 1].attn_norm : I.out_norm)
              : I.layer[l].ffn_norm;
      dsp::AddNorm(s, I.x, I.y, gamma, I.h, I.h16, nrows, I.spec.eps);
    }
    template<bool Bf>
    void swiglu() {
      dsp::Swiglu(s, I.g, I.u, Bf ? nullptr : I.a16, nrows * I.spec.ff,
                  Bf ? I.a32 : nullptr);
    }
    void bf_head() {
      fs::Bf16Gemv hg{};
      hg.k = kE;
      hg.x = I.h;
      hg.ldx = kE;
      hg.nb = nrows;
      hg.m[hg.n++] = {.w = I.target.output,
                      .rows = R,
                      .in = 0,
                      .y = I.base,
                      .ys = R,
                      .rowmap = I.head_ids};
      fs::GemvBf16(s, hg);
    }
    void q8_head() {
      dsp::Gemv8(s, I.head, R, kE, I.h16, I.base, nrows, I.qa, I.qs);
    }
    void head_delta() {
      if (delta)
        for (int g = 0; g < S; ++g)
          if (req[g].n > 0)
            delta(s, g, I.h + std::size_t(g) * B * kE,
                  I.base + std::size_t(g) * B * R, B, R, I.head_ids);
    }
    using Draw = void (Proposal::*)(int);
    std::array<Draw, dsp::kHeadSessions> draws{};
    void reset_state() {
      Check(hipMemsetAsync(I.state, 0,
                           std::size_t(S) * dsp::kRank * sizeof(float), s),
            "rnn state");
    }
    void select() {
      bool feedback = false;
      for (int g = 0; g < S; ++g) {
        if (depth > last_depth[g])
          continue;
        (this->*draws[g])(g);
        auto& request = req[g];
        request.done = depth;
        if (request.more && depth < last_depth[g]) {
          // Earlier confidence values are already in this lane's pinned row.
          const size_t offset = size_t(g) * I.proposal_capacity + depth - 1;
          Check(hipMemcpyAsync(I.h_conf + offset, I.d_conf + offset,
                               sizeof(float), hipMemcpyDeviceToHost, s),
                "proposal probability");
          feedback = true;
        }
      }
      if (!feedback)
        return;
      Check(hipStreamSynchronize(s), "proposal feedback");
      for (int g = 0; g < S; ++g) {
        if (!req[g].more || depth >= last_depth[g])
          continue;
        const float* probabilities = I.h_conf + size_t(g) * I.proposal_capacity;
        if (probabilities[depth - 1] == 0.F ||
            !(*req[g].more)(depth, probabilities))
          last_depth[g] = depth;
      }
    }
    void markov(const Op& op) {
      depth = static_cast<int>(op.layer);
      lr.count = 0;
      for (int g = 0; g < S; ++g)
        if (depth <= last_depth[g]) {
          dsp::MarkovArgs ma{.w1 = I.w1,
                             .wj = I.wj,
                             .bj = I.bj,
                             .h = I.h + std::size_t(g) * B * kE,
                             .f = req[g].st->f,
                             .state = I.state + g * dsp::kRank,
                             .joint = I.joint + g * 4 * dsp::kRank,
                             .prev = I.d_prev + g,
                             .row = depth};
          dsp::MarkovStep(s, ma);
          lr.base[lr.count] = I.base + (std::size_t(g) * B + depth) * R;
          lr.lat[lr.count] = ma.joint + 3 * dsp::kRank;
          lr.out[lr.count++] = I.logits + std::size_t(g) * R;
        }
    }
    template<bool Bf>
    void logits() {
      if (!lr.count)
        return;
      if constexpr (Bf)
        dsp::LrLogitsBf16Batch(s, I.score_bf16, I.score_bias, lr, R);
      else
        dsp::LrLogits8Batch(s, I.score_q8, I.score_scale, I.score_bias, lr, R);
    }
    template<bool Coupled>
    void draw(int g) {
      const auto offset = g * I.proposal_capacity;
      float* logits = I.logits + std::size_t(g) * R;
      float* ws = I.ws + g * (3 * 128 + 1);
      if constexpr (Coupled) {
        const auto& p = *req[g].coupled;
        dsp::CoupledSample(s, logits, R, I.head_ids, I.target.softcap,
                           p.temperature, p.min_p, p.u[depth - 1], ws,
                           I.d_tokens + offset, depth - 1, I.d_prev + g,
                           I.d_conf + offset);
      } else
        dsp::Argmax(s, logits, R, I.head_ids, ws, I.d_tokens + offset,
                    depth - 1, I.d_prev + g, I.d_conf + offset);
    }
  };
  std::array<core::plan::BlockProgram, dsp::kHeadSessions> blocks;

  void PrepareProposal() {
    using F = Proposal;
    using core::plan::FamilyKernel;
    core::plan::BlockTable kernels{
        {"embed", FamilyKernel<&F::embed>},
        {"qk_rope", FamilyKernel<&F::qk>},
        {"attn_f32", FamilyKernel<&F::attention<true>>},
        {"attn_f16", FamilyKernel<&F::attention<false>>},
        {"ffn_norm", FamilyKernel<&F::norm<false>>},
        {"next_norm", FamilyKernel<&F::norm<true>>},
        {"swiglu_f32", FamilyKernel<&F::swiglu<true>>},
        {"swiglu_f16", FamilyKernel<&F::swiglu<false>>},
        {"head_bf16", FamilyKernel<&F::bf_head>},
        {"head_q8", FamilyKernel<&F::q8_head>},
        {"head_delta", FamilyKernel<&F::head_delta>},
        {"markov", FamilyKernel<&F::markov>},
        {"lr_bf16", FamilyKernel<&F::logits<true>>},
        {"lr_q8", FamilyKernel<&F::logits<false>>},
        {"reset_state", FamilyKernel<&F::reset_state>},
        {"select", FamilyKernel<&F::select>}};
    for (auto name : {"qkv_bf16", "out_bf16", "gate_bf16", "down_bf16"})
      kernels.emplace(name, FamilyKernel<&F::project<true>>);
    for (auto name : {"qkv_q8", "out_q8", "gate_q8", "down_q8"})
      kernels.emplace(name, FamilyKernel<&F::project<false>>);
    const int query = spec.QueryWidth(), kv = spec.KvWidth();
    const int hidden = spec.hidden, intermediate = spec.ff;
    for (unsigned i = 0; i < spec.layers; ++i) {
      const auto& l = layer[i];
      proposal_groups[i] = {{
          {{l.wq, l.wk, l.wv}, {query, kv, kv}, {q, k, v}, 3, hidden, h, h16},
          {{l.wo}, {hidden}, {y}, 1, query, o32, o16},
          {{l.wg, l.wu},
           {intermediate, intermediate},
           {g, u},
           2,
           hidden,
           h,
           h16},
          {{l.wd}, {hidden}, {y}, 1, intermediate, a32, a16},
      }};
    }
    for (unsigned n = 0; n < blocks.size(); ++n)
      blocks[n] = core::plan::BlockProgram(
          {dsp::ProposalBlock(n + 1, spec.layers, bf16, head_bf16,
                              proposal_capacity),
           {}},
          kernels);
  }

  /// y_i = W_i x for the BF16 layer matrices (rows of k values), `rows`
  /// tokens of x (token stride ldx); y_i token stride = its row count.
  void Bf16(hipStream_t s, int n, const void* const* w, const int* m,
            float* const* y, int k, const float* x, int ldx, int rows) {
    fs::Bf16Gemv g{};
    g.k = k;
    g.x = x;
    g.ldx = ldx;
    g.nb = rows;
    for (int i = 0; i < n; ++i)
      g.m[g.n++] = {.w = w[i], .rows = m[i], .in = 0, .y = y[i], .ys = m[i]};
    fs::GemvBf16(s, g);
  }
  struct Injection {
    Impl& e;
    hipStream_t s;
    std::span<const Rows> rows;
    int m;
    std::span<const InjectCapture> captures{};
    int done{};
    unsigned Hidden() const { return e.spec.hidden; }
    unsigned Features() const { return e.spec.layers + 1; }
    template<class F>
    void each(F visit) {
      int off = 0;
      for (const Rows& r : rows) {
        if (r.n <= 0)
          continue;
        visit(r, off);
        off += r.n;
      }
    }
    void mix() {
      each([&](const Rows& r, int off) {
        dsp::MixArgs ma{.feat = r.feats,
                        .out = e.mix + std::size_t(off) * Features() * Hidden(),
                        .out16 = e.mix16 + std::size_t(off) * Hidden(),
                        .n = r.n,
                        .eps = e.spec.eps,
                        .ld16 = m};
        std::memcpy(ma.alpha, e.alpha, sizeof ma.alpha);
        for (unsigned l = 0; l < e.spec.layers; ++l)
          ma.w[l] = e.layer[l].ctx_norm;
        ma.w[e.spec.layers] = e.markov_norm;
        dsp::Mix(s, ma);
      });
    }
    void SaveMarkovFeature(float* destination, size_t row) const {
      const auto offset = (row * Features() + e.spec.layers) * Hidden();
      Check(
          hipMemcpyAsync(destination, e.mix + offset, Hidden() * sizeof(float),
                         hipMemcpyDeviceToDevice, s),
          "save draft feature");
    }
    void checkpoint() {
      for (const auto& cap : captures)
        if (cap.dst && cap.row >= done && cap.row < done + m)
          SaveMarkovFeature(cap.dst, cap.row - done);
    }
    template<bool Bf>
    void kv(const core::plan::BoundLaunch& op) {
      const auto l = op.layer;
      const void* w[]{e.layer[l].wk_ctx, e.layer[l].wv_ctx};
      const int width = e.spec.KvWidth();
      const int sizes[]{width, width};
      float* y[]{e.ikv, e.ikv + std::size_t(m) * width};
      if constexpr (Bf)
        e.Bf16(s, 2, w, sizes, y, Hidden(), e.mix + l * Hidden(),
               Features() * Hidden(), m);
      else
        dsp::Gemv8N(s, 2, w, sizes, Hidden(),
                    e.mix16 + std::size_t(l) * m * Hidden(), y, m, e.qa, e.qs);
    }
    template<bool Value>
    void dense(const core::plan::BoundLaunch& op) {
      const auto& layer = e.layer[op.layer];
      dsp::ProjectContext(
          s, Value ? layer.wv_ctx : layer.wk_ctx,
          e.mix16 + std::size_t(op.layer) * m * Hidden(),
          e.ikv + (Value ? std::size_t(m) * e.spec.KvWidth() : 0), m);
    }
    void store(const core::plan::BoundLaunch& op) {
      const auto l = op.layer;
      each([&](const Rows& r, int off) {
        const int width = e.spec.KvWidth();
        const auto& state = *r.st;
        dsp::KvStore(s, {.k = e.ikv + std::size_t(off) * width,
                         .v = e.ikv + std::size_t(m + off) * width,
                         .ldk = width,
                         .ldv = width,
                         .knorm = e.layer[l].k_ctx_norm,
                         .kc = static_cast<_Float16*>(state.k[l]),
                         .vc = static_cast<_Float16*>(state.v[l]),
                         .cap = static_cast<int>(state.cap[l]),
                         .pos0 = static_cast<int>(r.pos0),
                         .n = r.n,
                         .theta = e.spec.theta,
                         .eps = e.spec.eps});
      });
    }
    void finish() {
      each([&](const Rows& r, int off) {
        State& st = *r.st;
        SaveMarkovFeature(st.f, size_t(off) + r.n - 1);
        st.first = st.PrefixAt(r.pos0);
        st.valid = r.pos0 + r.n;
        st.f_pos = st.valid - 1;
      });
    }
  };
  std::array<core::plan::BlockProgram, 2> injection;
  void PrepareInjection() {
    using namespace core::plan;
    using F = Injection;
    static const BlockTable kernels{
        {"Mix", FamilyKernel<&F::mix>},
        {"Checkpoint", FamilyKernel<&F::checkpoint>},
        {"KVbf16", FamilyKernel<&F::kv<true>>},
        {"KVq8", FamilyKernel<&F::kv<false>>},
        {"KeyDense", FamilyKernel<&F::dense<false>>},
        {"ValueDense", FamilyKernel<&F::dense<true>>},
        {"Store", FamilyKernel<&F::store>},
        {"Markov", FamilyKernel<&F::finish>}};
    for (unsigned batched = 0; batched < injection.size(); ++batched)
      injection[batched] = BlockProgram(
          {InjectionList(spec.layers, bf16, batched), {}}, kernels);
  }
  void SubmitContext(hipStream_t stream, std::span<const Rows> rows, int count,
                     bool batched, std::span<const InjectCapture> captures = {},
                     int first = 0) {
    Injection context{*this, stream, rows, count, captures, first};
    if (!core::plan::ExecutePlan(injection[batched].launches(), &context))
      throw std::runtime_error("draft context submission failed");
  }
  void AllocateScratch() {
    using namespace dsp;
    const size_t lanes = kHeadSessions, rows = lanes * kBlock;
    using families::decoder::Workspace;
    const auto allocate = [&](std::size_t bytes) {
      return Reserve<std::byte>(bytes);
    };
    Workspace block(rows, allocate);
    block.Rows(spec.hidden, x, h, h16, y);
    block.Rows(spec.QueryWidth(), q, o16);
    block.Rows(spec.KvWidth(), k, v);
    block.Rows(spec.ff, g, u, a16);
    if (bf16) {
      block(o32, spec.QueryWidth());
      block(a32, spec.ff);
    }
    block(base, head_rows);
    block(qa, spec.ff);
    block(qs, spec.ff / 32);
    block.Elements(wsa, kProposalAttention.ScratchFloats());
    Workspace per_lane(lanes, allocate);
    per_lane(logits, head_rows);
    per_lane(state, kRank);
    per_lane(joint, 4 * kRank);
    per_lane(ws, 3 * 128 + 1);
    per_lane.Rows(1, d_anchor, d_prev, d_pos);
    Workspace context(kMaxInject, allocate);
    context(mix, kFeat * spec.hidden);
    context(mix16, spec.layers * spec.hidden);
    context(ikv, 2 * spec.KvWidth());
    Check(host_pinned.Allocate(&h_in, 2 * lanes * sizeof(int)),
          "pinned anchor positions");
    const size_t slots = lanes * proposal_capacity;
    if (slots) {
      d_tokens = Reserve<int>(slots);
      d_conf = Reserve<float>(slots);
      Check(host_pinned.Allocate(&h_tokens, slots * sizeof(int)),
            "pinned proposal tokens");
      Check(host_pinned.Allocate(&h_conf, slots * sizeof(float)),
            "pinned proposal confidence");
    }
  }

  // Keep the published vocabulary subset sorted by token ID for the coupled
  // categorical draw. At equal dictionary norm the smaller token ID wins.
  size_t LoadHead(const GgufTensorInfo& dictionary,
                  const GgufTensorInfo& bias) {
    using namespace dsp;
    const int vocab = target.vocab;
    head_rows = std::min(vocab, kProposalVocabularyRows);
    std::vector<float> energy;
    if (head_rows < vocab) {
      core::hip::DeviceBuffer<float> norms(vocab);
      RowNormSqBf16(nullptr, w1, vocab, norms.get());
      energy.resize(vocab);
      Check(hipMemcpy(energy.data(), norms.get(), norms.bytes(),
                      hipMemcpyDeviceToHost),
            "proposal dictionary energy");
    }
    const auto ids =
        core::speculative::SelectDraftVocabulary(vocab, head_rows, energy);
    head_ids = Copy<int>(ids);
    size_t bytes = ids.size() * sizeof(int);
    if (!head_bf16) {
      const size_t weight_bytes = ids.size() * Q8_0Bytes(kE);
      head = Reserve<uint8_t>(weight_bytes);
      GatherQ8Rows(nullptr, target.output, head_ids, head_rows, head);
      bytes += weight_bytes;
    }
    const auto* weight = static_cast<const uint16_t*>(dictionary.data);
    const auto* offset = static_cast<const float*>(bias.data);
    std::vector<uint16_t> selected(ids.size() * kRank);
    std::vector<float> offsets(ids.size());
    for (size_t row = 0; row < ids.size(); ++row) {
      std::copy_n(weight + size_t(ids[row]) * kRank, kRank,
                  selected.data() + row * kRank);
      offsets[row] = offset[ids[row]];
    }
    score_bias = Copy<float>(offsets);
    bytes += offsets.size() * sizeof(float);
    core::hip::DeviceBuffer<uint16_t> staging;
    if (bf16) {
      score_bf16 = Copy<uint16_t>(selected);
      bytes += selected.size() * sizeof(uint16_t);
    } else {
      staging.Reset(selected.size());
      Check(::gufo::hip::WeightUpload::CopyHost(staging.get(), selected.data(),
                                                staging.bytes()),
            "stage proposal dictionary");
      score_q8 = Reserve<int8_t>(selected.size());
      score_scale = Reserve<float>(ids.size());
      QuantizeScoreRows(nullptr, staging.get(), head_rows, score_q8,
                        score_scale);
      bytes += selected.size() + ids.size() * sizeof(float);
    }
    Check(hipStreamSynchronize(nullptr), "prepare proposal head");
    return bytes;
  }

  size_t Load(const GgufReader& file, DraftPrecision precision) {
    using namespace dsp;
    std::string error;
    spec = ReadDraftSpec(file, target.softcap);
    if (target.vocab <= 0 || !target.token_embd || !target.output ||
        !target.token_embd_norm)
      throw std::invalid_argument("empty drafter target");
    if (!DraftTargetSupported(static_cast<GgmlType>(target.token_embd_type),
                              static_cast<GgmlType>(target.output_type),
                              &error))
      throw std::runtime_error(error);
    const auto format = ClassifyDraftMatrices(spec, file, &error);
    if (!format)
      throw std::runtime_error(error);
    const auto stored = *format;
    const auto resident = core::weights::RequantizedBfloatRows(
        stored, precision != DraftPrecision::kAsStored);
    bf16 = families::decoder::BindResidentProjection(resident, 1, kE).widened;
    head_bf16 = families::decoder::BindResidentProjection(
                    static_cast<GgmlType>(target.output_type), 1, kE)
                    .widened;
    auto upload =
        ::gufo::hip::WeightUpload::Create(file.GetMappedRegions(), &error);
    if (!upload)
      throw std::runtime_error(error);
    core::WeightBudget total;
    const auto place = [&](const GgufTensorInfo& source, GgmlType to,
                           std::size_t rows,
                           std::size_t columns) -> const void* {
      const auto stride = core::weights::UploadedRowBytes(to, columns);
      const auto location = file.LocateData(source.data);
      if (!location || !stride || rows > SIZE_MAX / stride)
        throw std::runtime_error("invalid drafter tensor " +
                                 std::string(source.name));
      const auto bytes = rows * stride;
      auto* dest = Reserve<uint8_t>(bytes);
      if (!::gufo::hip::WeightUpload::PutRows(
              {source.data, upload.get(), location->shard,
               location->file_offset},
              source.type, to, rows, columns, dest, &error))
        throw std::runtime_error(error);
      total.Add(bytes);
      return dest;
    };
    core::weights::GgufBinder binder(file, &error);
    const auto f32 = [&](std::string_view name, size_t elements) {
      const auto& t =
          RequireDraftTensor(binder, error, name, GgmlType::kF32, elements);
      return static_cast<const float*>(place(t, t.type, 1, elements));
    };
    const auto bf = [&](std::string_view name, size_t rows, size_t columns) {
      const auto& t = RequireDraftTensor(binder, error, name, GgmlType::kBF16,
                                         rows * columns, columns);
      return static_cast<const uint16_t*>(place(t, t.type, rows, columns));
    };
    const families::decoder::Definition<families::decoder::Residual::Add,
                                        families::decoder::Block::Dense>
        graph{{spec.layers, 1}};
    for (const auto [physical, slot] : graph.Slots()) {
      const auto prefix = "blk." + std::to_string(physical) + ".";
      auto& dest = layer[slot];
      dest.attn_norm = f32(prefix + "attn_norm.weight", spec.hidden);
      dest.ffn_norm = f32(prefix + "ffn_norm.weight", spec.hidden);
      dest.ctx_norm = f32(prefix + "ctx_norm.weight", spec.hidden);
      dest.q_norm = f32(prefix + "attn_q_norm.weight", spec.head_dim);
      dest.k_norm = f32(prefix + "attn_k_norm.weight", spec.head_dim);
      dest.k_ctx_norm = f32(prefix + "attn_k_ctx_norm.weight", spec.head_dim);
      for (const auto& matrix : spec.Matrices()) {
        const auto& t = RequireDraftTensor(
            binder, error, prefix + std::string(matrix.suffix), stored,
            matrix.elements, matrix.input_columns);
        dest.*matrix.member =
            place(t, resident, matrix.output_rows, matrix.input_columns);
      }
    }
    // The checkpoint has one mask vector; the container repeats it per slot.
    const auto& masks =
        RequireDraftTensor(binder, error, "mask_embd.weight", GgmlType::kF32,
                           size_t(spec.block - 1) * spec.hidden, spec.hidden);
    const auto* mask_rows = static_cast<const uint32_t*>(masks.data);
    if (!std::equal(mask_rows + spec.hidden, mask_rows + masks.ElementCount(),
                    mask_rows))
      throw std::runtime_error("inconsistent repeated draft mask");
    mask = static_cast<const float*>(place(masks, masks.type, 1, spec.hidden));
    out_norm = f32("output_norm.weight", spec.hidden);
    markov_norm = f32("markov_ctx_norm.weight", spec.hidden);
    bj = f32("joint_proj.bias", 3 * kRank);
    wj = bf("joint_proj.weight", 3 * kRank, kJoint);
    w1 = bf("markov_w1.weight", target.vocab, kRank);
    for (unsigned j = 0; j < kFeat; ++j) {
      const auto name = j < kLayers
                            ? "blk." + std::to_string(j) + ".ctx_mix.weight"
                            : "markov_ctx_mix.weight";
      const auto& mix_weight =
          RequireDraftTensor(binder, error, name, GgmlType::kF32, kFeat);
      std::copy_n(static_cast<const float*>(mix_weight.data), kFeat, alpha[j]);
    }
    if (!upload->Finish(&error))
      throw std::runtime_error(error);
    const auto& dictionary =
        RequireDraftTensor(binder, error, "markov_w2.weight", GgmlType::kBF16,
                           std::size_t(target.vocab) * kRank, kRank);
    const auto& bias = RequireDraftTensor(binder, error, "markov_w2.bias",
                                          GgmlType::kF32, target.vocab);
    total.Add(LoadHead(dictionary, bias));
    return total.bytes;
  }
};

std::unique_ptr<Drafter> Drafter::Open(const std::string& path,
                                       const Target& target, std::string* error,
                                       DraftPrecision precision,
                                       uint32_t requested) {
  try {
    auto drafter = std::unique_ptr<Drafter>(new Drafter);
    drafter->impl_ = std::make_unique<Impl>();
    auto& state = *drafter->impl_;
    state.target = target;
    state.proposal_capacity = dsp::ProposalCapacity(requested);
    std::string why;
    auto file = GgufReader::OpenFile(path, &why);
    if (!file)
      throw std::runtime_error(why);
    drafter->weight_bytes_ = state.Load(*file, precision);
    state.AllocateScratch();
    state.PrepareInjection();
    state.PrepareProposal();
    return drafter;
  } catch (const std::exception& ex) {
    if (error)
      *error = "DSpark draft " + path + ": " + ex.what();
    return nullptr;
  }
}

Drafter::~Drafter() = default;

bool Drafter::bf16() const {
  return impl_->bf16;
}

void Drafter::Inject(hipStream_t s, State& st, const float* feats,
                     std::size_t pos0, int n,
                     std::span<const InjectCapture> captures) {
  for (int done = 0; done < n; done += Impl::kMaxInject) {
    const int m = std::min(n - done, Impl::kMaxInject);
    const Rows row{&st, feats + static_cast<std::size_t>(done) * kFeatureFloats,
                   pos0 + done, m};
    impl_->SubmitContext(s, {&row, 1}, m, false, captures, done);
  }
}
void Drafter::InjectRows(hipStream_t s, std::span<const Rows> rows) {
  while (!rows.empty()) {
    // A long session has its own tiled prefill plan. Consecutive smaller
    // sessions share the context-weight reads up to the batch row capacity.
    if (rows.front().n > kMaxRows) {
      const auto& row = rows.front();
      Inject(s, *row.st, row.feats, row.pos0, row.n);
      rows = rows.subspan(1);
      continue;
    }
    int count = 0;
    size_t lanes = 0;
    while (lanes < rows.size()) {
      const int add = std::max(rows[lanes].n, 0);
      if (add > kMaxRows - count)
        break;
      count += add;
      ++lanes;
    }
    if (count)
      impl_->SubmitContext(s, rows.first(lanes), count, true);
    rows = rows.subspan(lanes);
  }
}

void Drafter::ProposeBatch(hipStream_t s, std::span<Request> req) {
  Impl& I = *impl_;
  if (req.empty() || req.size() > I.blocks.size())
    throw std::runtime_error("inkling2 dspark: bad proposal batch");
  Impl::Proposal pass{I, s, req, head_delta_};
  dsp::ProposeDspark(
      req, I.proposal_capacity,
      [&](unsigned g, auto& lane) {
        pass.last_depth[g] = lane.n;
        pass.draws[g] = lane.coupled ? &Impl::Proposal::draw<true>
                                     : &Impl::Proposal::draw<false>;
        I.h_in[g] = lane.anchor;
        I.h_in[dsp::kHeadSessions + g] = static_cast<int>(lane.pos);
      },
      [&] {
        const std::array inputs{I.d_anchor, I.d_pos, I.d_prev};
        const int* src[]{I.h_in, I.h_in + I.blocks.size(), I.h_in};
        for (std::size_t i = 0; i < inputs.size(); ++i)
          Check(hipMemcpyAsync(inputs[i], src[i], req.size() * sizeof(int),
                               hipMemcpyHostToDevice, s),
                "stage proposal inputs");
        core::plan::ExecutePlan(I.blocks[req.size() - 1].launches(), &pass);
      },
      [&](unsigned lane, std::size_t count) {
        const auto base = std::size_t(lane) * I.proposal_capacity;
        const auto read = [&]<class T>(T* host, const T* device) {
          Check(hipMemcpyAsync(host + base, device + base, count * sizeof(T),
                               hipMemcpyDeviceToHost, s),
                "read proposal results");
        };
        read(I.h_tokens, I.d_tokens);
        read(I.h_conf, I.d_conf);
      },
      [&] { Check(hipStreamSynchronize(s), "propose sync"); }, I.h_tokens,
      I.h_conf);
}

}  // namespace gufo::models::inkling2
