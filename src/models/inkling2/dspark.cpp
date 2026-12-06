#include "src/models/inkling2/dspark.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <gufo/ext/experimental/weight_upload.hpp>
#include <gufo/ext/gguf_reader.hpp>
#include <gufo/ext/platform/prefault.hpp>
#include <stdexcept>
#include <string_view>
#include <vector>

#include "src/core/hip/host_allocations.hpp"
#include "src/models/inkling2/dspark_injection.hpp"
#include "src/models/inkling2/dspark_layout.hpp"
#include "src/models/inkling2/dspark_proposal_plan.hpp"
#include "src/models/inkling2/hip/dspark.hpp"
#include "src/models/inkling2/hip/fast.hpp"
#include "src/models/inkling2/hip/fast_bf16.hpp"
#include "src/models/inkling2/hip/kernels.hpp"

namespace gufo::models::inkling2 {
namespace fs = fast;
namespace kk = hip;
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

}  // namespace

struct Drafter::Impl {
  std::unique_ptr<GgufReader> reader;
  Target target{};
  std::vector<void*> allocs;
  float theta = 1e6f, eps = 1e-6f;

  struct Layer {
    const float *attn_norm, *ffn_norm, *q_norm, *k_norm, *k_ctx_norm, *ctx_norm;
    const void *wq, *wk, *wv, *wo, *wg, *wu, *wd, *wk_ctx, *wv_ctx;
  };
  std::array<Layer, 3> layer{};
  const float *mask = nullptr, *out_norm = nullptr, *markov_norm = nullptr,
              *bj = nullptr;
  const uint16_t *w1 = nullptr, *wj = nullptr;
  float alpha[4][4]{};
  // Layer matrices BF16 (exact BF16 kernels on F32 activations, BF16 Markov
  // table) rather than Q8_0; the target's head BF16 (read through head_ids)
  // rather than Q8_0 (gathered into `head`).
  bool bf16 = false;
  bool head_bf16 = false;
  std::uint16_t* ptb = nullptr;  // BF16 (W_U W_o)^T [256][kHeadRows]
  float* o32 = nullptr;          // BF16 layers: attention output [rows][3072]
  float* a32 = nullptr;          // BF16 layers: SwiGLU output [rows][9216]

  // scratch
  float *x, *h, *q, *k, *v, *y, *g, *u, *logits, *state, *joint, *ws, *wsa,
      *mix, *d_conf;
  // Low-rank Markov correction of the proposal head: pt = (W_U W_o)^T
  // [256][kHeadRows] int8, cb = W_U b_o, base = W_U h_i [8][kHeadRows].
  std::int8_t* pt = nullptr;  // int8, one scale per row (ps)
  float* ps = nullptr;
  float *cb = nullptr, *base = nullptr;
  // Proposal head: the target LM head's rows of the kHeadRows tokens with the
  // largest markov_w1 norms (the Loom package's choice), as a Q8_0 copy.
  static constexpr int kHeadRows = 65536;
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
  // work items of n = 1 .. 8 rows (one item each) for injections
  int* small_items = nullptr;
  int *it_n, *it_e, *it_s, *it_c;  // GEMM work items (n rows)
  static constexpr int kMaxInject = 2048;

  template<class T>
  T* Alloc(std::size_t n) {
    void* p = nullptr;
    Check(hipMalloc(&p, n * sizeof(T)), "scratch");
    allocs.push_back(p);
    return static_cast<T*>(p);
  }
  /// Streams the drafter's weights to the device without faulting the
  /// mapping (see DeviceWeights::Upload in engine.cpp).
  std::unique_ptr<::gufo::hip::WeightUpload> upload;
  ~Impl() {
    if (upload) {
      std::string ignored;
      (void)upload->Finish(&ignored);  // queued copies target `allocs`
    }
    for (void* p : allocs)
      (void)hipFree(p);
    // the staging copies run on the engine's streams: drain them first
    (void)hipDeviceSynchronize();
    host_pinned.Reset();
  }

  const GgufTensorInfo& Need(std::string_view name, GgmlType type,
                             std::uint64_t elements) const {
    const GgufTensorInfo* t = reader->FindTensor(name);
    if (t == nullptr)
      throw std::runtime_error("missing tensor " + std::string(name));
    if (t->type != type || t->ElementCount() != elements)
      throw std::runtime_error("unexpected tensor " + std::string(name));
    return *t;
  }
  const void* Upload(const GgufTensorInfo& t, std::size_t* total) {
    void* p = Alloc<char>(t.size_bytes);
    std::string error;
    if (!upload)
      upload =
          ::gufo::hip::WeightUpload::Create(reader->GetMappedRegions(), &error);
    if (!upload || !upload->CopyMapped(t.data, t.size_bytes, p, &error))
      throw std::runtime_error("weight upload: " + error);
    *total += t.size_bytes;
    return p;
  }
  const float* F32(std::string_view n, std::uint64_t e, std::size_t* tot) {
    return static_cast<const float*>(Upload(Need(n, GgmlType::kF32, e), tot));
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
    static constexpr int B = dsp::kBlock, R = kHeadRows;
    std::array<bool, dsp::kHeadSessions> live{};
    dsp::LrBatch lr{};
    int i = 0, lane = 0;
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
    void qk(const Op& op) {
      const auto g = op.shape.range;
      const auto row = std::size_t(g) * B;
      const auto& L = I.layer[op.layer];
      dsp::QkNormRope(s, I.q + row * 3072, I.k + row * 1024, L.q_norm, L.k_norm,
                      I.d_pos + g, I.theta, I.eps);
    }
    template<bool Bf>
    void attention(const Op& op) {
      const auto g = op.shape.range;
      const auto row = std::size_t(g) * B;
      const auto& st = *req[g].st;
      const auto l = op.layer;
      dsp::AttnArgs a{};
      a.q = I.q + row * 3072;
      a.k = I.k + row * 1024;
      a.v = I.v + row * 1024;
      a.kc = static_cast<const _Float16*>(st.k[l]);
      a.vc = static_cast<const _Float16*>(st.v[l]);
      a.cap = static_cast<int>(st.cap[l]);
      a.pos = I.d_pos + g;
      a.window = WindowLayer(l) ? static_cast<int>(kWindow) : 0;
      a.first = static_cast<int>(st.first);
      a.ws = I.wsa;
      if constexpr (Bf)
        a.out = I.o32 + row * 3072;
      else
        a.out16 = I.o16 + row * 3072;
      const int pos = static_cast<int>(req[g].pos),
                lo = std::max(a.first,
                              a.window ? std::max(0, pos - a.window) : 0);
      a.nsplits = std::clamp((std::max(0, pos - lo) + B + 127) / 128, 2,
                             dsp::kAttnSplits);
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
    void markov() {
      lr.count = 0;
      for (int g = 0; g < S; ++g)
        if (live[g]) {
          dsp::MarkovArgs ma{.w1 = I.w1,
                             .wj = I.wj,
                             .bj = I.bj,
                             .h = I.h + std::size_t(g) * B * kE,
                             .f = req[g].st->f,
                             .state = I.state + g * 256,
                             .joint = I.joint + g * 1024,
                             .prev = I.d_prev + g,
                             .row = i};
          dsp::MarkovStep(s, ma);
          lr.base[lr.count] = I.base + (std::size_t(g) * B + i) * R;
          lr.lat[lr.count] = ma.joint + 3 * dsp::kRank;
          lr.out[lr.count++] = I.logits + std::size_t(g) * R;
        }
    }
    template<bool Bf>
    void logits() {
      if constexpr (Bf)
        dsp::LrLogitsBf16Batch(s, I.ptb, I.cb, lr, R);
      else
        dsp::LrLogits8Batch(s, I.pt, I.ps, I.cb, lr, R);
    }
    template<bool Coupled>
    void draw() {
      const auto g = lane, offset = g * I.proposal_capacity;
      float* logits = I.logits + std::size_t(g) * R;
      float* ws = I.ws + g * (3 * 128 + 1);
      if constexpr (Coupled) {
        const auto& p = *req[g].coupled;
        dsp::CoupledSample(s, logits, R, I.head_ids, I.target.softcap,
                           p.temperature, p.min_p, p.u[i - 1], ws,
                           I.d_tokens + offset, i - 1, I.d_prev + g,
                           I.d_conf + offset);
      } else
        dsp::Argmax(s, logits, R, I.head_ids, ws, I.d_tokens + offset, i - 1,
                    I.d_prev + g, I.d_conf + offset);
    }
  };
  using ProposalPass = std::vector<core::plan::BoundLaunch>;
  std::array<ProposalPass, dsp::kHeadSessions> blocks;
  ProposalPass markov, draws[2];
  void PrepareProposal() {
    using F = Proposal;
    using core::plan::FamilyKernel;
    core::plan::KernelTable kernels{
        {"embed", FamilyKernel<F, &F::embed>},
        {"qk_rope", FamilyKernel<F, &F::qk>},
        {"attn_f32", FamilyKernel<F, &F::attention<true>>},
        {"attn_f16", FamilyKernel<F, &F::attention<false>>},
        {"ffn_norm", FamilyKernel<F, &F::norm<false>>},
        {"next_norm", FamilyKernel<F, &F::norm<true>>},
        {"swiglu_f32", FamilyKernel<F, &F::swiglu<true>>},
        {"swiglu_f16", FamilyKernel<F, &F::swiglu<false>>},
        {"head_bf16", FamilyKernel<F, &F::bf_head>},
        {"head_q8", FamilyKernel<F, &F::q8_head>},
        {"head_delta", FamilyKernel<F, &F::head_delta>},
        {"markov", FamilyKernel<F, &F::markov>},
        {"lr_bf16", FamilyKernel<F, &F::logits<true>>},
        {"lr_q8", FamilyKernel<F, &F::logits<false>>},
        {"argmax", FamilyKernel<F, &F::draw<false>>},
        {"coupled", FamilyKernel<F, &F::draw<true>>}};
    for (auto name : {"qkv_bf16", "out_bf16", "gate_bf16", "down_bf16"})
      kernels.emplace(name, FamilyKernel<F, &F::project<true>>);
    for (auto name : {"qkv_q8", "out_q8", "gate_q8", "down_q8"})
      kernels.emplace(name, FamilyKernel<F, &F::project<false>>);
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
      blocks[n] = BuildPlan(
          dsp::ProposalBlock(n + 1, layer.size(), bf16, head_bf16), kernels);
    markov = BuildPlan(dsp::ProposalMarkov(bf16), kernels);
    for (bool coupled : {false, true})
      draws[coupled] = BuildPlan(dsp::ProposalDraw(coupled), kernels);
  }

  /// A BF16 drafter quantized to Q8_0 at load (DraftPrecision::kQ8_0).
  bool q8_at_load = false;
  /// A layer matrix in the drafter's matrix type.
  const void* Mat(std::string_view n, std::uint64_t e, std::size_t* tot) {
    if (!q8_at_load)
      return Upload(Need(n, bf16 ? GgmlType::kBF16 : GgmlType::kQ8_0, e), tot);
    // llama.cpp's Q8_0 rule on the BF16 values (QuantizeBf16ToQ8_0; the
    // same bytes as Unsloth's Q8_0 drafter), in parallel slices of blocks.
    // (This reads the BF16 matrices through the mapping, about 0.5 GB of
    // page cache that the streamed upload of the other tensors avoids.)
    const auto& t = Need(n, GgmlType::kBF16, e);
    if (e % 32)
      throw std::runtime_error("drafter matrix not whole Q8_0 blocks");
    const auto* src = static_cast<const std::uint16_t*>(t.data);
    std::vector<std::uint8_t> q(Q8_0Bytes(e));
    QuantizeBf16ToQ8_0Parallel(src, e, q.data());
    void* p = Alloc<char>(q.size());
    Check(hipMemcpy(p, q.data(), q.size(), hipMemcpyHostToDevice),
          "weight upload");
    *tot += q.size();
    return p;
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
  const uint16_t* BF16(std::string_view n, std::uint64_t e, std::size_t* tot) {
    return static_cast<const uint16_t*>(
        Upload(Need(n, GgmlType::kBF16, e), tot));
  }

  fs::GemmItems Items(int* n_items, int* e, int* s, int* c, int rows,
                      int tile = 64) {
    fs::GemmItems it{};
    it.nitems = n_items;
    it.item_e = e;
    it.item_start = s;
    it.item_n = c;
    it.max_items = (rows + tile - 1) / tile;
    it.tile = tile;
    return it;
  }
  struct Injection {
    Impl& e;
    hipStream_t s;
    std::span<const Rows> rows;
    int m;
    std::span<const InjectCapture> captures{};
    int done{};
    fs::GemmItems it{};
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
    void items() {
      if (m <= 8) {
        int* b = e.small_items + (m - 1) * 4;
        it = e.Items(b, b + 1, b + 2, b + 3, m, 64);
      } else {
        const int tile = m >= 256 ? 128 : 64;
        const int ni = (m + tile - 1) / tile;
        // Pageable stack buffer: hipMemcpyAsync stages it before returning, so
        // back-to-back ubatches never overwrite each other's item lists.
        int items[1 + 2 * (Impl::kMaxInject / 64)];
        items[0] = ni;
        for (int i = 0; i < ni; ++i) {
          items[1 + i] = i * tile;
          items[1 + ni + i] = std::min(tile, m - i * tile);
        }
        Check(hipMemcpyAsync(e.it_n, items, 4, hipMemcpyHostToDevice, s),
              "items");
        Check(
            hipMemcpyAsync(e.it_s, items + 1, ni * 4, hipMemcpyHostToDevice, s),
            "items");
        Check(hipMemcpyAsync(e.it_c, items + 1 + ni, ni * 4,
                             hipMemcpyHostToDevice, s),
              "items");
        it = e.Items(e.it_n, e.it_e, e.it_s, e.it_c, m, tile);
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
    void checkpoint() {
      for (const auto& cap : captures)
        if (cap.dst && cap.row >= done && cap.row < done + m)
          Check(hipMemcpyAsync(
                    cap.dst,
                    e.mix +
                        (static_cast<std::size_t>(cap.row - done) * 4 + 3) * kE,
                    kE * 4, hipMemcpyDeviceToDevice, s),
                "markov checkpoint");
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
      fs::GemmDense(s, Value ? layer.wv_ctx : layer.wk_ctx, 1024, kE,
                    e.mix16 + static_cast<std::size_t>(op.layer) * m * kE,
                    e.ikv + (Value ? static_cast<std::size_t>(m) * 1024 : 0),
                    it);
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
        if (r.pos0 > st.valid || r.pos0 < st.first)
          st.first = r.pos0;  // a gap: the context before pos0 is missing
        // the Markov context of the request's last row
        Check(
            hipMemcpyAsync(
                st.f,
                e.mix + (static_cast<std::size_t>(off + r.n - 1) * 4 + 3) * kE,
                kE * 4, hipMemcpyDeviceToDevice, s),
            "markov context");
        st.f_pos = r.pos0 + static_cast<std::size_t>(r.n) - 1;
        st.valid = r.pos0 + static_cast<std::size_t>(r.n);
      });
    }
  };
  std::array<std::vector<core::plan::BoundLaunch>, 2> injection;
  void PrepareInjection() {
    using namespace core::plan;
    using F = Injection;
    static const KernelTable kernels{
        {"Items", FamilyKernel<F, &F::items>},
        {"Mix", FamilyKernel<F, &F::mix>},
        {"Checkpoint", FamilyKernel<F, &F::checkpoint>},
        {"KVbf16", FamilyKernel<F, &F::kv<true>>},
        {"KVq8", FamilyKernel<F, &F::kv<false>>},
        {"KeyDense", FamilyKernel<F, &F::dense<false>>},
        {"ValueDense", FamilyKernel<F, &F::dense<true>>},
        {"Store", FamilyKernel<F, &F::store>},
        {"Markov", FamilyKernel<F, &F::finish>}};
    for (unsigned batched = 0; batched < injection.size(); ++batched)
      injection[batched] = BuildPlan(InjectionList(bf16, batched), kernels);
  }
};

std::unique_ptr<Drafter> Drafter::Open(const std::string& path,
                                       const Target& target, std::string* error,
                                       DraftPrecision precision,
                                       std::uint32_t requested) {
  std::unique_ptr<Drafter> d(new Drafter());
  try {
    auto impl = std::make_unique<Impl>();
    impl->proposal_capacity = dsp::ProposalCapacity(requested);
    std::string err;
    impl->reader = GgufReader::OpenFile(path, &err);
    if (!impl->reader)
      throw std::runtime_error(err);
    const GgufReader& r = *impl->reader;
    if (r.GetMetadataString("general.architecture").value_or("") != "dflash")
      throw std::runtime_error("not a DFlash/DSpark GGUF");
    // llama.cpp's layout (#32218): per-layer ctx_mix (already softmaxed),
    // ctx_norm, markov_w1 over the tokenizer rows, and markov_w2 plus bias,
    // the Markov output folded through the BF16 unembedding.
    auto u32 = [&](const char* k) { return r.GetMetadataUint32(k); };
    if (u32("dflash.block_count") != 3u ||
        u32("dflash.embedding_length") != 2304u ||
        u32("dflash.feed_forward_length") != 9216u ||
        u32("dflash.attention.head_count") != 24u ||
        u32("dflash.attention.head_count_kv") != 8u ||
        u32("dflash.block_size") != dsp::kBlock ||
        // llama.cpp's n_swa: the block's 1024 previous positions plus 1
        u32("dflash.attention.sliding_window") != 1025u)
      throw std::runtime_error("unsupported DSpark hyperparameters");
    {
      const auto* m = r.FindMetadata("dflash.target_layers");
      const auto* v =
          m ? std::get_if<std::vector<std::uint64_t>>(&m->value) : nullptr;
      const auto* vi =
          m ? std::get_if<std::vector<std::int64_t>>(&m->value) : nullptr;
      std::vector<std::int64_t> ids;
      if (v)
        ids.assign(v->begin(), v->end());
      else if (vi)
        ids = *vi;
      if (ids != std::vector<std::int64_t>{5, 23, 41, 48})
        throw std::runtime_error("unsupported DSpark target layers");
    }
    impl->theta = r.GetMetadataFloat32("dflash.rope.freq_base").value_or(1e6f);
    impl->eps = r.GetMetadataFloat32("dflash.attention.layer_norm_rms_epsilon")
                    .value_or(1e-6f);
    impl->target = target;
    std::size_t tot = 0;
    Impl& I = *impl;
    {
      std::string why;
      if (!DraftTargetSupported(static_cast<GgmlType>(target.token_embd_type),
                                static_cast<GgmlType>(target.output_type),
                                &why))
        throw std::runtime_error(why);
      const auto type = ClassifyDraftMatrices(r, &why);
      if (!type)
        throw std::runtime_error(why);
      I.q8_at_load =
          *type == DraftMatrixType::kBF16 && precision == DraftPrecision::kQ8_0;
      I.bf16 = *type == DraftMatrixType::kBF16 && !I.q8_at_load;
      I.head_bf16 =
          static_cast<GgmlType>(target.output_type) == GgmlType::kBF16;
    }
    for (int l = 0; l < 3; ++l) {
      const std::string b = "blk." + std::to_string(l) + ".";
      auto& L = I.layer[l];
      L.attn_norm = I.F32(b + "attn_norm.weight", kE, &tot);
      L.ffn_norm = I.F32(b + "ffn_norm.weight", kE, &tot);
      L.q_norm = I.F32(b + "attn_q_norm.weight", 128, &tot);
      L.k_norm = I.F32(b + "attn_k_norm.weight", 128, &tot);
      L.k_ctx_norm = I.F32(b + "attn_k_ctx_norm.weight", 128, &tot);
      L.ctx_norm = I.F32(b + "ctx_norm.weight", kE, &tot);
      L.wq = I.Mat(b + "attn_q.weight", 2304ull * 3072, &tot);
      L.wk = I.Mat(b + "attn_k.weight", 2304ull * 1024, &tot);
      L.wv = I.Mat(b + "attn_v.weight", 2304ull * 1024, &tot);
      L.wo = I.Mat(b + "attn_output.weight", 3072ull * 2304, &tot);
      L.wg = I.Mat(b + "ffn_gate.weight", 2304ull * 9216, &tot);
      L.wu = I.Mat(b + "ffn_up.weight", 2304ull * 9216, &tot);
      L.wd = I.Mat(b + "ffn_down.weight", 9216ull * 2304, &tot);
      L.wk_ctx = I.Mat(b + "attn_k_ctx.weight", 2304ull * 1024, &tot);
      L.wv_ctx = I.Mat(b + "attn_v_ctx.weight", 2304ull * 1024, &tot);
    }
    {
      // one mask row per draft slot, all copies of the checkpoint's one row
      constexpr int kSlots = dsp::kBlock - 1;
      const auto& m = I.Need("mask_embd.weight", GgmlType::kF32,
                             static_cast<std::uint64_t>(kE) * kSlots);
      const auto* row = static_cast<const char*>(m.data);
      for (int i = 1; i < kSlots; ++i)
        if (std::memcmp(row, row + static_cast<std::size_t>(i) * kE * 4,
                        static_cast<std::size_t>(kE) * 4) != 0)
          throw std::runtime_error("per-slot DSpark mask embeddings");
      void* p = I.Alloc<float>(kE);
      Check(hipMemcpy(p, row, static_cast<std::size_t>(kE) * 4,
                      hipMemcpyHostToDevice),
            "weight upload");
      tot += static_cast<std::size_t>(kE) * 4;
      I.mask = static_cast<const float*>(p);
    }
    I.out_norm = I.F32("output_norm.weight", kE, &tot);
    I.markov_norm = I.F32("markov_ctx_norm.weight", kE, &tot);
    I.bj = I.F32("joint_proj.bias", 768, &tot);
    I.wj = I.BF16("joint_proj.weight", 768ull * 5120, &tot);
    // markov_w1: one row per tokenizer token
    const auto w1_rows = static_cast<std::uint64_t>(target.vocab);
    I.w1 = I.BF16("markov_w1.weight", 256ull * w1_rows, &tot);
    // The kernels below read these weights.
    if (I.upload) {
      std::string upload_error;
      const bool uploaded = I.upload->Finish(&upload_error);
      I.upload.reset();
      if (!uploaded)
        throw std::runtime_error("weight upload: " + upload_error);
    }
    // the converter's softmax of each fuse row: layers 0-2, then the head
    for (int j = 0; j < 4; ++j) {
      const std::string n = j < 3
                                ? "blk." + std::to_string(j) + ".ctx_mix.weight"
                                : std::string("markov_ctx_mix.weight");
      std::memcpy(I.alpha[j], I.Need(n, GgmlType::kF32, 4).data,
                  sizeof(I.alpha[j]));
    }
    d->weight_bytes_ = tot;
    constexpr int B = dsp::kBlock;
    constexpr int S = dsp::kHeadSessions;  // ProposeBatch: a slice per session
    I.x = I.Alloc<float>(S * B * kE);
    I.h = I.Alloc<float>(S * B * kE);
    I.h16 = I.Alloc<_Float16>(S * B * kE);
    I.q = I.Alloc<float>(S * B * 3072);
    I.k = I.Alloc<float>(S * B * 1024);
    I.v = I.Alloc<float>(S * B * 1024);
    I.o16 = I.Alloc<_Float16>(S * B * 3072);
    I.y = I.Alloc<float>(S * B * kE);
    I.g = I.Alloc<float>(S * B * 9216);
    I.u = I.Alloc<float>(S * B * 9216);
    I.a16 = I.Alloc<_Float16>(S * B * 9216);
    I.qa = I.Alloc<char>(static_cast<std::size_t>(S) * B * 9216);
    I.qs = I.Alloc<float>(static_cast<std::size_t>(S) * B * (9216 / 32));
    I.logits = I.Alloc<float>(static_cast<std::size_t>(S) * Impl::kHeadRows);
    I.state = I.Alloc<float>(S * 256);
    I.joint = I.Alloc<float>(S * 1024);
    I.ws = I.Alloc<float>(S * (3 * 128 + 1));
    if (I.bf16) {
      I.o32 = I.Alloc<float>(S * B * 3072);
      I.a32 = I.Alloc<float>(S * B * 9216);
    }
    {
      // the kHeadRows text tokens with the largest markov_w1 rows (computed on
      // the device from the already-uploaded I.w1 so the host mapping is not
      // scanned)
      const int V = target.vocab;
      float* d_norms = nullptr;
      Check(hipMalloc(reinterpret_cast<void**>(&d_norms),
                      static_cast<std::size_t>(V) * sizeof(float)),
            "w1 norms");
      dsp::RowNormSqBf16(nullptr, I.w1, V, d_norms);
      std::vector<float> h_norms(static_cast<std::size_t>(V));
      Check(hipMemcpy(h_norms.data(), d_norms,
                      static_cast<std::size_t>(V) * sizeof(float),
                      hipMemcpyDeviceToHost),
            "w1 norms");
      (void)hipFree(d_norms);
      std::vector<std::pair<float, int>> norm(static_cast<std::size_t>(V));
      for (int t = 0; t < V; ++t)
        norm[static_cast<std::size_t>(t)] = {
            h_norms[static_cast<std::size_t>(t)], t};
      const int keep = std::min(Impl::kHeadRows, V);
      std::partial_sort(norm.begin(), norm.begin() + keep, norm.end(),
                        [](const auto& a, const auto& b) {
                          return a.first > b.first ||
                                 (a.first == b.first && a.second < b.second);
                        });
      std::vector<int> ids(static_cast<std::size_t>(keep));
      for (int i = 0; i < keep; ++i)
        ids[static_cast<std::size_t>(i)] =
            norm[static_cast<std::size_t>(i)].second;
      std::sort(ids.begin(), ids.end());
      I.head_ids = I.Alloc<int>(ids.size());
      Check(hipMemcpy(I.head_ids, ids.data(), ids.size() * 4,
                      hipMemcpyHostToDevice),
            "head ids");
      if (!I.head_bf16) {
        I.head = I.Alloc<char>(ids.size() * (2304 / 32) * 34);
        dsp::GatherQ8Rows(nullptr, target.output, I.head_ids,
                          static_cast<int>(ids.size()), I.head);
        tot += ids.size() * (2304 / 32) * 34;
      }
      // A BF16 head is read in place: its rows head_ids[r] (GemvBf16 row map).

      // (W_U W_o)^T and W_U b_o as [256][R] int8 + [R] bias: gather the
      // selected BF16 rows in row-major order and transpose+quantize on device.
      const int R = static_cast<int>(ids.size());
      const auto& w2t = I.Need("markov_w2.weight", GgmlType::kBF16,
                               256ull * static_cast<std::uint64_t>(V));
      const auto& b2t = I.Need("markov_w2.bias", GgmlType::kF32,
                               static_cast<std::uint64_t>(V));
      const auto* w2h = static_cast<const std::uint16_t*>(w2t.data);
      const auto* b2h = static_cast<const float*>(b2t.data);
      std::vector<std::uint16_t> w2_sel(static_cast<std::size_t>(R) * 256);
      std::vector<float> cb_sel(static_cast<std::size_t>(R));
      for (int i = 0; i < R; ++i) {
        const auto t =
            static_cast<std::size_t>(ids[static_cast<std::size_t>(i)]);
        std::memcpy(&w2_sel[static_cast<std::size_t>(i) * 256], w2h + t * 256,
                    256 * sizeof(std::uint16_t));
        cb_sel[static_cast<std::size_t>(i)] = b2h[t];
      }
      I.cb = I.Alloc<float>(static_cast<std::size_t>(R));
      I.base = I.Alloc<float>(static_cast<std::size_t>(dsp::kHeadSessions) *
                              dsp::kBlock * R);
      if (I.bf16) {
        // the BF16 rows as they are, transposed to [256][R] (the logits
        // kernel reads four consecutive rows per thread and rank)
        std::vector<std::uint16_t> t(static_cast<std::size_t>(R) * 256);
        for (int i = 0; i < R; ++i)
          for (int j = 0; j < 256; ++j)
            t[static_cast<std::size_t>(j) * R + i] =
                w2_sel[static_cast<std::size_t>(i) * 256 + j];
        I.ptb = I.Alloc<std::uint16_t>(t.size());
        Check(hipMemcpy(I.ptb, t.data(), t.size() * sizeof(std::uint16_t),
                        hipMemcpyHostToDevice),
              "lr tables");
        tot += t.size() * sizeof(std::uint16_t);
      } else {
        std::uint16_t* dw2 = nullptr;
        Check(hipMalloc(reinterpret_cast<void**>(&dw2),
                        w2_sel.size() * sizeof(std::uint16_t)),
              "lr out");
        Check(
            hipMemcpy(dw2, w2_sel.data(), w2_sel.size() * sizeof(std::uint16_t),
                      hipMemcpyHostToDevice),
            "lr tables");
        I.pt = I.Alloc<std::int8_t>(static_cast<std::size_t>(256) * R);
        I.ps = I.Alloc<float>(static_cast<std::size_t>(R));
        dsp::QuantPtBf16(nullptr, dw2, R, I.pt, I.ps);
        Check(hipDeviceSynchronize(), "lr tables");
        (void)hipFree(dw2);
        tot +=
            static_cast<std::size_t>(256) * R + static_cast<std::size_t>(R) * 4;
      }
      Check(hipMemcpy(I.cb, cb_sel.data(),
                      static_cast<std::size_t>(R) * sizeof(float),
                      hipMemcpyHostToDevice),
            "lr bias");
      Check(hipDeviceSynchronize(), "lr tables");
      tot += static_cast<std::size_t>(R) * 4;
    }
    I.wsa = I.Alloc<float>(static_cast<std::size_t>(dsp::kHeads) *
                           dsp::kAttnSplits * B * (128 + 2));
    I.mix = I.Alloc<float>(static_cast<std::size_t>(Impl::kMaxInject) * 4 * kE);
    I.mix16 =
        I.Alloc<_Float16>(static_cast<std::size_t>(Impl::kMaxInject) * 3 * kE);
    I.ikv = I.Alloc<float>(static_cast<std::size_t>(Impl::kMaxInject) * 2048);
    I.d_anchor = I.Alloc<int>(dsp::kHeadSessions);
    I.d_pos = I.Alloc<int>(dsp::kHeadSessions);
    I.d_prev = I.Alloc<int>(dsp::kHeadSessions);
    I.it_n = I.Alloc<int>(1);
    I.it_e = I.Alloc<int>(Impl::kMaxInject / 64);
    I.it_s = I.Alloc<int>(Impl::kMaxInject / 64);
    I.it_c = I.Alloc<int>(Impl::kMaxInject / 64);
    Check(I.host_pinned.Allocate(&I.h_in, 2 * dsp::kHeadSessions * sizeof(int)),
          "pinned");
    const auto slots = S * I.proposal_capacity;
    if (slots > 0) {
      I.d_tokens = I.Alloc<int>(slots);
      I.d_conf = I.Alloc<float>(slots);
      static_assert(alignof(int) == alignof(float));
      Check(I.host_pinned.Allocate(&I.h_tokens,
                                   slots * (sizeof(int) + sizeof(float))),
            "pinned proposals");
      I.h_conf = reinterpret_cast<float*>(I.h_tokens + slots);
    }
    I.small_items = I.Alloc<int>(8 * 4);
    {
      int host[8 * 4];
      for (int r = 0; r < 8; ++r) {
        host[r * 4] = 1;
        host[r * 4 + 1] = 0;
        host[r * 4 + 2] = 0;
        host[r * 4 + 3] = r + 1;
      }
      Check(hipMemcpy(I.small_items, host, sizeof host, hipMemcpyHostToDevice),
            "items");
    }
    {
      std::vector<int> zeros(Impl::kMaxInject / 64, 0);
      Check(hipMemcpy(I.it_e, zeros.data(), zeros.size() * 4,
                      hipMemcpyHostToDevice),
            "items");
    }
    // The host reads (mask row, alpha, markov tables) are done: drop the
    // mapping's pages from the process.
    for (const auto& region : I.reader->GetMappedRegions())
      ::gufo::platform::ReleaseMappedPages(region.data, region.size);
    impl->PrepareInjection();
    I.PrepareProposal();
    d->impl_ = std::move(impl);
  } catch (const std::exception& e) {
    if (error)
      *error = std::string("DSpark draft ") + path + ": " + e.what();
    return nullptr;
  }
  return d;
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
  Impl& I = *impl_;
  int m = 0;
  for (const auto& r : rows)
    m += std::max(r.n, 0);
  if (m == 0)
    return;
  if (m > kMaxRows) {
    for (const auto& r : rows)
      Inject(s, *r.st, r.feats, r.pos0, r.n);
    return;
  }
  Impl::Injection frame{I, s, rows, m};
  core::plan::ExecutePlan(I.injection[1], &frame);
}

int Drafter::Propose(hipStream_t s, State& st, std::int32_t anchor,
                     std::size_t pos, int n, std::int32_t* out,
                     float* confidence, const More& more,
                     const Coupled* coupled) {
  Request r{.st = &st,
            .anchor = anchor,
            .pos = pos,
            .n = n,
            .out = out,
            .confidence = confidence,
            .more = more ? &more : nullptr,
            .coupled = coupled};
  ProposeBatch(s, std::span<Request>(&r, 1));
  return r.done;
}

void Drafter::ProposeBatch(hipStream_t s, std::span<Request> req) {
  Impl& I = *impl_;
  const int S = static_cast<int>(req.size());
  if (S < 1 || S > dsp::kHeadSessions)
    throw std::runtime_error("inkling2 dspark: bad proposal batch");
  Impl::Proposal pass{I, s, req, head_delta_};
  std::array<const Impl::ProposalPass*, dsp::kHeadSessions> draws{};
  int nmax = 0;
  for (int g = 0; g < S; ++g) {
    req[g].n = std::clamp(req[g].n, 0, I.proposal_capacity);
    req[g].done = 0;
    pass.live[g] = req[g].n > 0;
    draws[g] = &I.draws[req[g].coupled != nullptr];
    nmax = std::max(nmax, req[g].n);
    I.h_in[g] = req[g].anchor;
    I.h_in[dsp::kHeadSessions + g] = static_cast<int>(req[g].pos);
  }
  if (nmax == 0)
    return;
  Check(hipMemcpyAsync(I.d_anchor, I.h_in, 4 * S, hipMemcpyHostToDevice, s),
        "anchor");
  Check(hipMemcpyAsync(I.d_pos, I.h_in + dsp::kHeadSessions, 4 * S,
                       hipMemcpyHostToDevice, s),
        "pos");
  Check(hipMemcpyAsync(I.d_prev, I.h_in, 4 * S, hipMemcpyHostToDevice, s),
        "prev");
  auto run = [&](const Impl::ProposalPass& p) {
    core::plan::ExecutePlan(p, &pass, [] { return true; }, [] { return true; });
  };
  run(I.blocks[S - 1]);
  Check(hipMemsetAsync(I.state, 0, static_cast<std::size_t>(S) * 256 * 4, s),
        "rnn state");
  auto& live = pass.live;
  for (int i = 1; i <= nmax; ++i) {
    bool any_more = false;
    pass.i = i;
    run(I.markov);
    for (int g = 0; g < S; ++g) {
      if (!live[g])
        continue;
      auto& rq = req[g];
      pass.lane = g;
      run(*draws[g]);
      rq.done = i;
      if (i >= rq.n)
        live[g] = false;
      else if (rq.more != nullptr)
        any_more = true;
    }
    if (any_more) {  // read this step's probabilities to decide on the next
      for (int g = 0; g < S; ++g)
        if (live[g] && req[g].more != nullptr)
          Check(hipMemcpyAsync(I.h_conf + g * I.proposal_capacity,
                               I.d_conf + g * I.proposal_capacity,
                               static_cast<std::size_t>(i) * 4,
                               hipMemcpyDeviceToHost, s),
                "confidence");
      Check(hipStreamSynchronize(s), "propose step");
      for (int g = 0; g < S; ++g)
        if (live[g] && req[g].more != nullptr &&
            (I.h_conf[g * I.proposal_capacity + i - 1] == 0.f ||
             !(*req[g].more)(i, I.h_conf + g * I.proposal_capacity)))
          live[g] = false;
    }
    if (std::none_of(live.begin(), live.begin() + S, [](bool b) { return b; }))
      break;
  }
  for (int g = 0; g < S; ++g) {
    const std::size_t d = static_cast<std::size_t>(req[g].done);
    Check(hipMemcpyAsync(I.h_tokens + g * I.proposal_capacity,
                         I.d_tokens + g * I.proposal_capacity, d * 4,
                         hipMemcpyDeviceToHost, s),
          "drafts");
    Check(hipMemcpyAsync(I.h_conf + g * I.proposal_capacity,
                         I.d_conf + g * I.proposal_capacity, d * 4,
                         hipMemcpyDeviceToHost, s),
          "confidence");
  }
  Check(hipStreamSynchronize(s), "propose sync");
  for (int g = 0; g < S; ++g) {
    // A proposal row without finite logits ends the chain. Already queued
    // Markov steps used the last valid prev and their proposals are discarded.
    const int* tokens = I.h_tokens + g * I.proposal_capacity;
    const int* end = std::find(tokens, tokens + req[g].done, -1);
    req[g].done = static_cast<int>(end - tokens);
    if (req[g].done == 0)
      continue;
    std::memcpy(req[g].out, tokens, req[g].done * sizeof(*tokens));
    if (req[g].confidence != nullptr)
      std::memcpy(req[g].confidence, I.h_conf + g * I.proposal_capacity,
                  req[g].done * sizeof(float));
  }
}

}  // namespace gufo::models::inkling2
