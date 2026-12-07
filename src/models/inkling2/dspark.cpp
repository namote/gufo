#include "src/models/inkling2/dspark.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <string_view>
#include <vector>

#include "src/core/gguf_config_schema.hpp"
#include "src/core/hip/device_buffer.hpp"
#include "src/core/hip/host_allocations.hpp"
#include "src/core/hip/weight_upload.hpp"
#include "src/core/text/capacities.hpp"
#include "src/core/weights/encoding.hpp"
#include "src/core/weights/gguf_binder.hpp"
#include "src/families/decoder/operands.hpp"
#include "src/kernels/rocm/attention/row_geometry.hpp"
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

const GgufTensorInfo& RequireDraftTensor(const GgufReader& file,
                                         std::string_view name, GgmlType type,
                                         uint64_t count, uint64_t columns = 0) {
  std::string error;
  core::weights::GgufBinder binder(file, &error);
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
void ReadDraftShape(const GgufReader& file, float target_softcap, float& theta,
                    float& eps) {
  namespace gg = gufo::config::gguf;
  using namespace dsp;
  if (file.GetMetadataString("general.architecture") != "dflash")
    throw std::runtime_error("invalid draft architecture");
  gg::Reader draft(file, "dflash");
  draft.Expect<unsigned>(
      {{gufo::config::num_hidden_layers, kLayers},
       {gufo::config::hidden_size, kEmbd},
       {gufo::config::intermediate_size, kFf},
       {gufo::config::num_attention_heads, kHeads},
       {gufo::config::num_key_value_heads, kKvHeads},
       {gg::block_size, kBlock},
       {gufo::config::sliding_window, Drafter::kWindow + 1}});
  for (auto field : {gufo::config::head_dim, gg::value_dim, gg::rotary_dim})
    if (draft.Optional(field, unsigned{kHead}) != kHead)
      throw std::runtime_error("unsupported drafter " + draft.Key(field));
  if (draft.Has(gufo::config::max_position_embeddings))
    draft.UInt(gufo::config::max_position_embeddings);
  constexpr std::array<unsigned, kFeat> visits{5, 23, 41, 48};
  if (!std::ranges::equal(draft.Array(gg::target_layers), visits))
    throw std::runtime_error("unsupported drafter feature visits");
  if (draft.Has(gg::sliding_pattern)) {
    const auto flags = draft.Array(gg::sliding_pattern);
    if (flags.size() != kLayers)
      throw std::runtime_error("invalid drafter sliding window pattern");
    for (int l = 0; l < kLayers; ++l)
      if (flags[l] != Drafter::WindowLayer(l))
        throw std::runtime_error("unsupported drafter sliding window pattern");
  }
  for (const auto [field, expected] :
       {std::pair<gg::Field, bool>{"sample_from_anchor", false},
        {"has_confidence_head", false},
        {"has_markov_context", true}})
    if (draft.Has(field) && draft.Boolean(field) != expected)
      throw std::runtime_error("unsupported drafter " + draft.Key(field));
  constexpr gg::Field softcap{"final_logit_softcapping", 0};
  if (draft.Has(softcap))
    draft.Expect<float>({{softcap, target_softcap}});
  theta = draft.Optional(gufo::config::rope_theta, 1e6F);
  eps = draft.Optional(gufo::config::rms_norm_eps, 1e-6F);
  draft.CheckKeys();
}
}  // namespace

struct Drafter::Impl {
  using Buffer = core::hip::DeviceBuffer<>;
  std::vector<Buffer> storage;
  Target target{};
  float theta{}, eps{};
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
        auto offset = std::size_t(g) * B * kE;
        dsp::Embed(s, I.target.token_embd, I.target.token_embd_type,
                   I.target.token_embd_norm, I.d_anchor + g, I.mask,
                   I.layer[0].attn_norm, I.x + offset, I.h + offset,
                   I.h16 + offset, I.eps);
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
      return ports.Rows(std::size_t(op.shape.range) * B, 3072, 1024, 0);
    }
    void qk(const Op& op) {
      const auto row = attention_rows(op);
      const auto& L = I.layer[op.layer];
      dsp::QkNormRope(s, row.q, row.k, L.q_norm, L.k_norm,
                      I.d_pos + op.shape.range, I.theta, I.eps);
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
        a.out16 = I.o16 + row * 3072;
      const int pos = static_cast<int>(req[g].pos);
      const int begin = std::max<int>(
          a.first, ::gufo::hip::attention::WindowBegin(pos, a.window));
      const int keys = std::max(0, pos - begin) + B;
      a.nsplits = std::clamp((keys + 127) / 128, 2, dsp::kAttnSplits);
      dsp::Attn(s, a);
    }
    template<bool Next>
    void norm(const Op& op) {
      const auto l = op.layer;
      const auto* gamma =
          Next
              ? (l + 1 < I.layer.size() ? I.layer[l + 1].attn_norm : I.out_norm)
              : I.layer[l].ffn_norm;
      dsp::AddNorm(s, I.x, I.y, gamma, I.h, I.h16, nrows, I.eps);
    }
    template<bool Bf>
    void swiglu() {
      dsp::Swiglu(s, I.g, I.u, Bf ? nullptr : I.a16, nrows * 9216,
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
  using ProposalPass = std::vector<core::plan::BoundLaunch>;
  std::array<ProposalPass, dsp::kHeadSessions> blocks;

  void PrepareProposal() {
    using F = Proposal;
    using core::plan::FamilyKernel;
    core::plan::KernelTable kernels{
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
    for (std::size_t i = 0; i < layer.size(); ++i) {
      const auto& l = layer[i];
      auto bind = [&](dsp::Projection r, ProjectionGroup group) {
        proposal_groups[i][static_cast<unsigned>(r)] = group;
      };
      bind(dsp::Projection::Qkv,
           {{l.wq, l.wk, l.wv}, {3072, 1024, 1024}, {q, k, v}, 3, kE, h, h16});
      bind(dsp::Projection::AttentionOut,
           {{l.wo}, {kE}, {y}, 1, 3072, o32, o16});
      bind(dsp::Projection::GateUp,
           {{l.wg, l.wu}, {9216, 9216}, {g, u}, 2, kE, h, h16});
      bind(dsp::Projection::Down, {{l.wd}, {kE}, {y}, 1, 9216, a32, a16});
    }
    for (unsigned n = 0; n < blocks.size(); ++n)
      blocks[n] = BuildPlan(dsp::ProposalBlock(n + 1, layer.size(), bf16,
                                               head_bf16, proposal_capacity),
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
        dsp::MixArgs ma{};
        ma.feat = r.feats;
        std::memcpy(ma.alpha, e.alpha, sizeof ma.alpha);
        for (int l = 0; l < 3; ++l)
          ma.w[l] = e.layer[l].ctx_norm;
        ma.w[3] = e.markov_norm;
        ma.out = e.mix + static_cast<std::size_t>(off) * 4 * kE;
        ma.out16 = e.mix16 + static_cast<std::size_t>(off) * kE;
        ma.n = r.n;
        ma.ld16 = m;
        ma.eps = e.eps;
        dsp::Mix(s, ma);
      });
    }
    void SaveMarkovFeature(float* destination, size_t row) const {
      const size_t mix_row = row * dsp::kFeat + dsp::kLayers;
      Check(hipMemcpyAsync(destination, e.mix + mix_row * kE,
                           kE * sizeof(float), hipMemcpyDeviceToDevice, s),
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
      const int sizes[]{1024, 1024};
      float* y[]{e.ikv, e.ikv + static_cast<std::size_t>(m) * 1024};
      if constexpr (Bf)
        e.Bf16(s, 2, w, sizes, y, kE, e.mix + l * kE, 4 * kE, m);
      else
        dsp::Gemv8N(s, 2, w, sizes, kE,
                    e.mix16 + static_cast<std::size_t>(l) * m * kE, y, m, e.qa,
                    e.qs);
    }
    template<bool Value>
    void dense(const core::plan::BoundLaunch& op) {
      const auto& layer = e.layer[op.layer];
      dsp::ProjectContext(s, Value ? layer.wv_ctx : layer.wk_ctx,
                          e.mix16 + size_t(op.layer) * m * kE,
                          e.ikv + (Value ? size_t(m) * dsp::kKV : 0), m);
    }
    void store(const core::plan::BoundLaunch& op) {
      const auto l = op.layer;
      each([&](const Rows& r, int off) {
        State& st = *r.st;
        dsp::KvStoreArgs ka{};
        ka.k = e.ikv + static_cast<std::size_t>(off) * 1024;
        ka.v = e.ikv + static_cast<std::size_t>(m) * 1024 +
               static_cast<std::size_t>(off) * 1024;
        ka.ldk = ka.ldv = 1024;
        ka.knorm = e.layer[l].k_ctx_norm;
        ka.kc = static_cast<_Float16*>(st.k[l]);
        ka.vc = static_cast<_Float16*>(st.v[l]);
        ka.cap = static_cast<int>(st.cap[l]);
        ka.pos0 = static_cast<int>(r.pos0);
        ka.n = r.n;
        ka.theta = e.theta;
        ka.eps = e.eps;
        dsp::KvStore(s, ka);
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
  std::array<std::vector<core::plan::BoundLaunch>, 2> injection;
  void PrepareInjection() {
    using namespace core::plan;
    using F = Injection;
    static const KernelTable kernels{
        {"Mix", FamilyKernel<&F::mix>},
        {"Checkpoint", FamilyKernel<&F::checkpoint>},
        {"KVbf16", FamilyKernel<&F::kv<true>>},
        {"KVq8", FamilyKernel<&F::kv<false>>},
        {"KeyDense", FamilyKernel<&F::dense<false>>},
        {"ValueDense", FamilyKernel<&F::dense<true>>},
        {"Store", FamilyKernel<&F::store>},
        {"Markov", FamilyKernel<&F::finish>}};
    for (unsigned batched = 0; batched < injection.size(); ++batched)
      injection[batched] = BuildPlan(InjectionList(bf16, batched), kernels);
  }
  void AllocateScratch() {
    using namespace dsp;
    const size_t lanes = kHeadSessions, rows = lanes * kBlock;
    x = Reserve<float>(rows * kE);
    h = Reserve<float>(rows * kE);
    h16 = Reserve<_Float16>(rows * kE);
    q = Reserve<float>(rows * kQ);
    k = Reserve<float>(rows * kKV);
    v = Reserve<float>(rows * kKV);
    y = Reserve<float>(rows * kE);
    g = Reserve<float>(rows * kFf);
    u = Reserve<float>(rows * kFf);
    o16 = Reserve<_Float16>(rows * kQ);
    a16 = Reserve<_Float16>(rows * kFf);
    if (bf16) {
      o32 = Reserve<float>(rows * kQ);
      a32 = Reserve<float>(rows * kFf);
    }
    base = Reserve<float>(rows * head_rows);
    logits = Reserve<float>(lanes * head_rows);
    state = Reserve<float>(lanes * kRank);
    joint = Reserve<float>(lanes * 4 * kRank);
    ws = Reserve<float>(lanes * (3 * 128 + 1));
    wsa = Reserve<float>(size_t(kHeads) * kAttnSplits * kBlock * (kHead + 2));
    qa = Reserve<int8_t>(rows * kFf);
    qs = Reserve<float>(rows * (kFf / 32));
    mix = Reserve<float>(size_t(kMaxInject) * kFeat * kE);
    mix16 = Reserve<_Float16>(size_t(kMaxInject) * kLayers * kE);
    ikv = Reserve<float>(size_t(kMaxInject) * 2 * kKV);
    d_anchor = Reserve<int>(lanes);
    d_prev = Reserve<int>(lanes);
    d_pos = Reserve<int>(lanes);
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
  size_t LoadHead(const GgufReader& file) {
    using namespace dsp;
    const int vocab = target.vocab;
    head_rows = std::min(vocab, 65536);
    std::vector<int> ids(vocab);
    std::iota(ids.begin(), ids.end(), 0);
    if (head_rows < vocab) {
      core::hip::DeviceBuffer<float> norms(vocab);
      RowNormSqBf16(nullptr, w1, vocab, norms.get());
      std::vector<float> energy(vocab);
      Check(hipMemcpy(energy.data(), norms.get(), norms.bytes(),
                      hipMemcpyDeviceToHost),
            "proposal dictionary energy");
      if (!std::all_of(energy.begin(), energy.end(),
                       [](float e) { return std::isfinite(e); }))
        throw std::runtime_error("nonfinite proposal dictionary row");
      std::nth_element(
          ids.begin(), ids.begin() + head_rows, ids.end(), [&](int a, int b) {
            return energy[a] == energy[b] ? a < b : energy[a] > energy[b];
          });
      ids.resize(head_rows);
      std::sort(ids.begin(), ids.end());
    }
    head_ids = Copy<int>(ids);
    size_t bytes = ids.size() * sizeof(int);
    if (!head_bf16) {
      const size_t weight_bytes = ids.size() * Q8_0Bytes(kE);
      head = Reserve<uint8_t>(weight_bytes);
      GatherQ8Rows(nullptr, target.output, head_ids, head_rows, head);
      bytes += weight_bytes;
    }
    const auto& dictionary =
        RequireDraftTensor(file, "markov_w2.weight", GgmlType::kBF16,
                           size_t(vocab) * kRank, kRank);
    const auto& bias =
        RequireDraftTensor(file, "markov_w2.bias", GgmlType::kF32, vocab);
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
    ReadDraftShape(file, target.softcap, theta, eps);
    if (target.vocab <= 0 || !target.token_embd || !target.output ||
        !target.token_embd_norm)
      throw std::invalid_argument("empty drafter target");
    if (!DraftTargetSupported(static_cast<GgmlType>(target.token_embd_type),
                              static_cast<GgmlType>(target.output_type),
                              &error))
      throw std::runtime_error(error);
    const auto format = ClassifyDraftMatrices(file, &error);
    if (!format)
      throw std::runtime_error(error);
    const auto stored =
        *format == DraftMatrixType::kBF16 ? GgmlType::kBF16 : GgmlType::kQ8_0;
    const bool convert = precision == DraftPrecision::kQ8_0 &&
                         core::weights::UploadEncodingFor(
                             core::weights::UploadRole::kRequantizeBf16,
                             stored) == core::weights::UploadEncoding::kQ8_0;
    const auto resident = convert ? GgmlType::kQ8_0 : stored;
    bf16 = resident == GgmlType::kBF16;
    head_bf16 = static_cast<GgmlType>(target.output_type) == GgmlType::kBF16;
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
    const auto f32 = [&](std::string_view name, size_t elements) {
      const auto& t = RequireDraftTensor(file, name, GgmlType::kF32, elements);
      return static_cast<const float*>(place(t, t.type, 1, elements));
    };
    const auto bf = [&](std::string_view name, size_t rows, size_t columns) {
      const auto& t = RequireDraftTensor(file, name, GgmlType::kBF16,
                                         rows * columns, columns);
      return static_cast<const uint16_t*>(place(t, t.type, rows, columns));
    };
    for (size_t l = 0; l < layer.size(); ++l) {
      const auto prefix = "blk." + std::to_string(l) + ".";
      auto& dest = layer[l];
      dest.attn_norm = f32(prefix + "attn_norm.weight", kE);
      dest.ffn_norm = f32(prefix + "ffn_norm.weight", kE);
      dest.ctx_norm = f32(prefix + "ctx_norm.weight", kE);
      dest.q_norm = f32(prefix + "attn_q_norm.weight", kHead);
      dest.k_norm = f32(prefix + "attn_k_norm.weight", kHead);
      dest.k_ctx_norm = f32(prefix + "attn_k_ctx_norm.weight", kHead);
      for (const auto& spec : kDraftMatrices) {
        const auto& t =
            RequireDraftTensor(file, prefix + std::string(spec.suffix), stored,
                               spec.elements, spec.input_columns);
        dest.*spec.member =
            place(t, resident, spec.output_rows, spec.input_columns);
      }
    }
    // The checkpoint has one mask vector; the container repeats it per slot.
    const auto& masks = RequireDraftTensor(
        file, "mask_embd.weight", GgmlType::kF32, size_t(kBlock - 1) * kE, kE);
    const auto* mask_rows = static_cast<const uint32_t*>(masks.data);
    if (!std::equal(mask_rows + kE, mask_rows + masks.ElementCount(),
                    mask_rows))
      throw std::runtime_error("inconsistent repeated draft mask");
    mask = static_cast<const float*>(place(masks, masks.type, 1, kE));
    out_norm = f32("output_norm.weight", kE);
    markov_norm = f32("markov_ctx_norm.weight", kE);
    bj = f32("joint_proj.bias", 3 * kRank);
    wj = bf("joint_proj.weight", 3 * kRank, kJoint);
    w1 = bf("markov_w1.weight", target.vocab, kRank);
    for (unsigned j = 0; j < kFeat; ++j) {
      const auto name = j < kLayers
                            ? "blk." + std::to_string(j) + ".ctx_mix.weight"
                            : "markov_ctx_mix.weight";
      const auto& mix_weight =
          RequireDraftTensor(file, name, GgmlType::kF32, kFeat);
      std::copy_n(static_cast<const float*>(mix_weight.data), kFeat, alpha[j]);
    }
    if (!upload->Finish(&error))
      throw std::runtime_error(error);
    total.Add(LoadHead(file));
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
    Impl::Injection frame{*impl_, s, {&row, 1}, m, captures, done};
    core::plan::ExecutePlan(impl_->injection[0], &frame);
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
    if (count) {
      Impl::Injection frame{*impl_, s, rows.first(lanes), count};
      core::plan::ExecutePlan(impl_->injection[1], &frame);
    }
    rows = rows.subspan(lanes);
  }
}

void Drafter::ProposeBatch(hipStream_t s, std::span<Request> req) {
  Impl& I = *impl_;
  const int S = static_cast<int>(req.size());
  if (S < 1 || S > dsp::kHeadSessions)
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
        Check(
            hipMemcpyAsync(I.d_anchor, I.h_in, 4 * S, hipMemcpyHostToDevice, s),
            "anchor");
        Check(hipMemcpyAsync(I.d_pos, I.h_in + dsp::kHeadSessions, 4 * S,
                             hipMemcpyHostToDevice, s),
              "pos");
        Check(hipMemcpyAsync(I.d_prev, I.h_in, 4 * S, hipMemcpyHostToDevice, s),
              "prev");
        core::plan::ExecutePlan(I.blocks[S - 1], &pass);
      },
      [&](unsigned g, std::size_t d) {
        Check(hipMemcpyAsync(I.h_tokens + g * I.proposal_capacity,
                             I.d_tokens + g * I.proposal_capacity, d * 4,
                             hipMemcpyDeviceToHost, s),
              "drafts");
        Check(hipMemcpyAsync(I.h_conf + g * I.proposal_capacity,
                             I.d_conf + g * I.proposal_capacity, d * 4,
                             hipMemcpyDeviceToHost, s),
              "confidence");
      },
      [&] { Check(hipStreamSynchronize(s), "propose sync"); }, I.h_tokens,
      I.h_conf);
}

}  // namespace gufo::models::inkling2
