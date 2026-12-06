#include "src/models/inkling2/engine.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <gufo/ext/experimental/state_memory.hpp>
#include <gufo/ext/experimental/weight_upload.hpp>
#include <gufo/ext/platform/prefault.hpp>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>
#include <string>

#include "src/core/adapt/projection_terms.hpp"
#include "src/core/hip/host_allocations.hpp"
#include "src/ext/session_state_hip.hpp"
#include "src/models/inkling2/adaptation.hpp"
#include "src/models/inkling2/decode_plan.hpp"
#include "src/models/inkling2/dspark_layout.hpp"
#include "src/models/inkling2/hip/fast.hpp"
#include "src/models/inkling2/hip/fast_bf16.hpp"
#include "src/models/inkling2/hip/fast_plan.hpp"
#include "src/models/inkling2/hip/kernels.hpp"
#include "src/models/inkling2/hip/kvarn.hpp"
#include "src/models/inkling2/hip/prefill_bf16.hpp"
#include "src/models/inkling2/launch_plan.hpp"

namespace gufo::models::inkling2 {
namespace {

using adapt::LoraDevice;
using kernels::rocm::adapt::LoraRows;
using kernels::rocm::adapt::LoraSpan;
using kernels::rocm::adapt::LoraWord;

namespace kk = hip;
namespace fs = fast;

constexpr int kEmbd = 2304;
constexpr int kQ = 3072;   // 24 heads x 128
constexpr int kKV = 1024;  // 8 heads x 128
constexpr int kRel = 384;  // 24 heads x 16
constexpr int kConvChannels = 1024 + 1024 + 2304 + 2304;
constexpr int kConvOffK = 0, kConvOffV = 1024, kConvOffAttn = 2048,
              kConvOffFfn = 2048 + 2304;
constexpr int kLogitChunk = 64;

}  // namespace

std::shared_mutex& CaptureGate() {
  static std::shared_mutex m;
  return m;
}

namespace {

void Check(hipError_t e, const char* what) {
  if (e != hipSuccess)
    throw std::runtime_error(std::string("inkling2: ") + what + ": " +
                             hipGetErrorString(e));
}

/// Device memory only: weights and scratch are read by every step, and a
/// managed fallback would put them in host RAM on Windows (separate from the
/// GPU's carve-out) without saying so.
void* AllocDevice(std::size_t bytes, const char* what) {
  void* p = nullptr;
  const hipError_t e = hipMalloc(&p, std::max<std::size_t>(bytes, 1));
  if (e != hipSuccess || p == nullptr) {
    (void)hipGetLastError();
    throw std::runtime_error(
        std::string("inkling2: cannot allocate ") + what + " (" +
        std::to_string(bytes) +
        " bytes of device memory): " + hipGetErrorString(e));
  }
  return p;
}

/// Device copies of every tensor of the GGUF, found again from the host pointer
/// of a bound TensorRef.
class DeviceWeights {
public:
  ~DeviceWeights() {
    for (auto& r : regions_)
      (void)hipFree(r.dev);
  }
  /// Reads the file through hip::WeightUpload, which streams it to the device
  /// without faulting the mapping: a copy through the mapping keeps the whole
  /// file resident in the process (on Windows in its working set), which the
  /// RAM prompt cache, sized from free host memory, then lacks.
  void Upload(const core::GgufReader& reader, const Inkling2Weights& weights,
              std::size_t* total) {
    std::size_t sum = 0;
    for (const auto& v : weights.widened) {  // F32 copies of BF16 small tensors
                                             // (not in the file mapping)
      const std::size_t bytes = v->size() * sizeof(float);
      void* dev = AllocDevice(bytes, "widened weights");
      regions_.push_back(
          {reinterpret_cast<std::uintptr_t>(v->data()), bytes, dev});
      Check(hipMemcpy(dev, v->data(), bytes, hipMemcpyHostToDevice),
            "weight upload");
      sum += bytes;
    }
    // BF16 matrices retyped to Q8_0 (DensePrecision::kQ8_0): quantized here
    // from the mapping in slices (no whole host copy) and never uploaded as
    // BF16; the streamed upload below skips their file bytes. The mapping
    // pages this reads stay faulted in until Engine::Create releases them.
    std::set<std::uintptr_t> quantized;
    {
      std::vector<const TensorRef*> retyped;
      ForEachTensor(weights, [&](const std::string&, const TensorRef& t) {
        if (t.q8_from_bf16)
          retyped.push_back(&t);
      });
      constexpr std::uint64_t kSliceBlocks = 1u << 20;  // 34 MiB of Q8_0
      std::vector<std::uint8_t> stage;
      for (const TensorRef* t : retyped) {
        const auto a = reinterpret_cast<std::uintptr_t>(t->data);
        const std::uint64_t blocks = t->Elements() / 32;
        if (t->size_bytes != blocks * 34 || !quantized.insert(a).second)
          throw std::runtime_error("inkling2: bad Q8_0 dense retyping");
        void* dev = AllocDevice(t->size_bytes, "Q8_0 dense weights");
        regions_.push_back({a, t->size_bytes, dev});
        stage.resize(std::min(blocks, kSliceBlocks) * 34);
        const auto* src = static_cast<const std::uint16_t*>(t->data);
        for (std::uint64_t b0 = 0; b0 < blocks; b0 += kSliceBlocks) {
          const std::uint64_t nb = std::min(kSliceBlocks, blocks - b0);
          QuantizeBf16ToQ8_0Parallel(src + b0 * 32, nb * 32, stage.data());
          Check(hipMemcpy(static_cast<char*>(dev) + b0 * 34, stage.data(),
                          nb * 34, hipMemcpyHostToDevice),
                "weight upload");
        }
        sum += t->size_bytes;
      }
    }
    std::string error;
    auto upload =
        ::gufo::hip::WeightUpload::Create(reader.GetMappedRegions(), &error);
    if (!upload)
      throw std::runtime_error("inkling2: weight upload: " + error);
    bool ok = true;
    for (const auto& t : reader.GetTensors()) {
      if (t.size_bytes == 0 ||
          quantized.contains(reinterpret_cast<std::uintptr_t>(t.data)))
        continue;
      void* dev = nullptr;
      try {
        dev = AllocDevice(t.size_bytes, std::string(t.name).c_str());
      } catch (...) {
        (void)upload->Finish(&error);  // queued copies still target regions_
        throw;
      }
      regions_.push_back(
          {reinterpret_cast<std::uintptr_t>(t.data), t.size_bytes, dev});
      sum += t.size_bytes;
      if (!upload->CopyMapped(t.data, t.size_bytes, dev, &error)) {
        ok = false;
        break;
      }
    }
    // Finish waits for every queued copy, also after a failed one.
    if (!upload->Finish(&error) || !ok)
      throw std::runtime_error("inkling2: weight upload: " + error);
    std::sort(regions_.begin(), regions_.end(),
              [](const Region& a, const Region& b) { return a.base < b.base; });
    *total = sum;
  }
  [[nodiscard]] const void* Ptr(const TensorRef& t) const {
    const auto a = reinterpret_cast<std::uintptr_t>(t.data);
    auto it = std::upper_bound(
        regions_.begin(), regions_.end(), a,
        [](std::uintptr_t v, const Region& r) { return v < r.base; });
    if (it == regions_.begin())
      throw std::runtime_error("inkling2: tensor not uploaded");
    --it;
    if (a + t.size_bytes > it->base + it->size)
      throw std::runtime_error("inkling2: tensor not uploaded");
    return static_cast<const char*>(it->dev) + (a - it->base);
  }

private:
  struct Region {
    std::uintptr_t base;
    std::size_t size;
    void* dev;
  };
  std::vector<Region> regions_;
};

}  // namespace

struct Engine::Impl {
  Engine* eng = nullptr;
  const Inkling2Config* cfg = nullptr;
  const Inkling2Weights* w = nullptr;
  hipStream_t s = nullptr;
  // Prefill side stream for projections that run beside larger ones.
  hipStream_t ps = nullptr;
  hipEvent_t ev_fork = nullptr, ev_join = nullptr;
  // Cancellable passes: the last two visits' ends (see MaybeYield).
  hipEvent_t ev_visit[2] = {};
  // Decode steps: dense weights are read on a side stream while the
  // latency-bound mixes, controllers, router and attention run (the DRAM is
  // mostly idle then), so their GEMVs find them in the last-level cache: the
  // next visit's q projection (and its loop controllers) beside the expert
  // input and router, the gate projection beside the attention inputs, the
  // output projection and the router beside the attention. The expert GEMVs
  // between a prefetch and its use stream with DLC loads, which do not
  // allocate in that cache. Eight blocks (four loads in flight per thread)
  // reach the DRAM rate; more take CUs and bandwidth from the main chain.
  // Only where Engine::Create measured it to pay: on Windows/TheRock 10.0 the
  // side stream's cross-queue waits in the replayed graph cost more than the
  // prefetch saves (decode 39.4 tok/s with it, 46.0 without at C = 1).
  static constexpr int kPrefetchBlocks = 8;
  bool decode_prefetch = false;
  hipStream_t dps = nullptr;
  hipEvent_t ev_pf = nullptr, ev_pfj = nullptr;
  static bool Fence(hipStream_t producer, hipStream_t consumer,
                    hipEvent_t event) {
    Check(hipEventRecord(event, producer), "lane record");
    Check(hipStreamWaitEvent(consumer, event, 0), "lane wait");
    return true;
  }
  // DSpark drafter (Engine::AttachDrafter) and the target features it reads:
  // the inputs of visit slots 5, 29 and 47 and the final normed output, [row]
  // [4][2304]. Each live Forward owns its prefill rows across yields.
  std::shared_ptr<Drafter> dsp;
  float* d_feat = nullptr;
  std::vector<std::shared_ptr<float>> prefill_features;
  std::shared_ptr<float> AcquireFeatures() {
    for (const auto& rows : prefill_features)
      if (rows.use_count() == 1)
        return rows;
    const std::shared_lock<std::shared_mutex> gate(CaptureGate());
    const auto bytes =
        static_cast<std::size_t>(U) * Drafter::kFeatureFloats * sizeof(float);
    auto* p = static_cast<float*>(AllocDevice(bytes, "prefill draft features"));
    return prefill_features.emplace_back(
        std::shared_ptr<float>(p, [](float* q) { (void)hipFree(q); }));
  }
  struct UbatchCheckpoint {
    std::size_t index = 0;
    std::size_t position = 0;
    int local_t = 0;  // tokens from ubatch start (1..T)
    float* conv = nullptr;
    float* draft_f = nullptr;
    std::vector<float> logits;
  };
  std::vector<UbatchCheckpoint>* ubatch_cps = nullptr;
  // Interior checkpoint state for Engine::kMaxPassCheckpoints boundaries,
  // allocated once (convolution histories at Init, drafter features at
  // AttachDrafter). A prefill run inside another's yield finds it busy and
  // allocates its own.
  static constexpr std::size_t kCpConvFloats =
      static_cast<std::size_t>(48) * kConvChannels * 3;
  float* cp_conv = nullptr;
  float* cp_draft_f = nullptr;
  bool cp_busy = false;

  // ---- KVarN global visits ----
  // Rotated rows of the groups a launch quantizes (decode rows or a prompt
  // chunk's groups; the prefill stream and the decode stream never run at
  // once: each step synchronizes the other first).
  __half* kvarn_staging = nullptr;
  // The FP16 K and V of one visit's prefix while a prompt chunk attends to
  // it: [rows][1024] each, grown on demand.
  void* kvarn_ws = nullptr;
  std::size_t kvarn_ws_rows = 0;
  __half* KvarnWsK() const { return static_cast<__half*>(kvarn_ws); }
  __half* KvarnWsV() const {
    return static_cast<__half*>(kvarn_ws) + kvarn_ws_rows * kKV;
  }
  void EnsureKvarnWorkspace(std::size_t rows) {
    if (rows <= kvarn_ws_rows)
      return;
    // Whole ubatches, so a growing prompt reallocates once per ubatch.
    const std::size_t grown = (rows + static_cast<std::size_t>(U) - 1) / U * U;
    const std::shared_lock<std::shared_mutex> gate(CaptureGate());
    if (kvarn_ws != nullptr) {
      Check(hipStreamSynchronize(s), "kvarn workspace sync");
      Check(hipFree(kvarn_ws), "kvarn workspace free");
      kvarn_ws = nullptr;
      kvarn_ws_rows = 0;
    }
    kvarn_ws = AllocDevice(grown * kKV * 2 * sizeof(__half), "KVarN workspace");
    kvarn_ws_rows = grown;
  }

  void CaptureFeature(hipStream_t st, const float* src, int rows, int f,
                      float* dst) {
    Check(hipMemcpy2DAsync(dst + static_cast<std::size_t>(f) * kEmbd,
                           Drafter::kFeatureFloats * 4, src, kEmbd * 4,
                           kEmbd * 4, static_cast<std::size_t>(rows),
                           hipMemcpyDeviceToDevice, st),
          "feature copy");
  }
  const float* msg_inv = nullptr;  // [4][T] inverse RMS of the visit's msgs
  DeviceWeights dw;
  std::vector<void*> scratch_allocs;
  std::array<float*, 24> msgq{};
  float* msgq_all = nullptr;

  int U = 512;
  int T = 0;     // tokens of the running ubatch
  int pos0 = 0;  // position of the first token of the running ubatch

  // activations (all [U][dim] F32 unless noted)
  float *cur, *prelude, *bankout;
  float* blocks[6];
  float* bank[4];
  float *mixed, *ctl[3], *in[3], *msgs, *msgs_next, *minv[2], *xinv, *gate64;
  float *Qb, *Kb, *Vb, *Rb, *Gb, *Sb, *Ob, *AOp, *AO, *h, *hn, *mixf, *rlog,
      *wts;
  float *dynK, *dynV, *gu, *act, *ye, *moe;
  int* ids_d;
  int* tok_d;
  int* off_d;
  int* sorted_d;
  float* logits_d;
  int nblocks = 0;

  // ---- decode (T = 1) state: separate small buffers, a device slot table and
  // HIP graphs ----
  // The decode kernels of a layer (fs::PlanDecode). The Q8_0/NVFP4 flags
  // are taken first; the BF16 ones (exact BF16 tier, fast_bf16.hpp) only for
  // layers without them.
  struct DenseMatrix {
    const void* weight{};
    int type{}, rows{}, cols{};
    using RunFn = void (*)(const DenseMatrix&, hipStream_t, const float*, int,
                           float*, int, int, int);
    RunFn launch{};
    void Run(hipStream_t st, const float* x, int ldx, float* out, int ldo,
             int n, int count = 0) const {
      launch(*this, st, x, ldx, out, ldo, n, count ? count : rows);
    }
    void Bind(const TensorRef& t, const void* data) {
      weight = data;
      type = static_cast<int>(t.type);
      rows = static_cast<int>(t.ne[1]);
      cols = static_cast<int>(t.ne[0]);
      // Inputs are aligned device rows with stride kEmbd or kQ.
      if (type == kk::kTBF16 && fs::Bf16SupportedK(cols))
        launch = [](const DenseMatrix& m, hipStream_t st, const float* x,
                    int ldx, float* y, int ldy, int n, int count) {
          fs::Bf16Gemv g{};
          g.k = m.cols;
          g.x = x;
          g.ldx = ldx;
          g.nb = n;
          g.m[g.n++] = {
              .w = m.weight, .rows = count, .in = 0, .y = y, .ys = ldy};
          fs::GemvBf16(st, g);
        };
      else
        launch = [](const DenseMatrix& m, hipStream_t st, const float* x,
                    int ldx, float* y, int ldy, int n, int count) {
          kk::Gemm(st, m.type, m.weight, count, m.cols, x, ldx, y, ldy, n);
        };
    }
  };
  DenseMatrix head_matrix;
  struct LayerFast : fs::LayerPlan {
    std::array<DenseMatrix, 9> dense;
    std::vector<core::plan::BoundLaunch> adapted_experts;
    adapt::ProjectionTerms inputs, output, expert_gate, expert_down;
    bool expert_terms() const {
      return !expert_gate.empty() || !expert_down.empty();
    }
    void* bt = nullptr;     // f16 [1024][16] relative bias table
    bool tiny_pad = false;  // F32 copies (padded to 64 rows) of sink / conv
                            // projections exist
    float *sink_f = nullptr, *kconv_f = nullptr, *vconv_f = nullptr;
  };
  std::array<LayerFast, 24> lf{};
  bool batch_ok = false;  // fs::DecodePlan::batch_capable
  hipStream_t ds = nullptr;
  // prefill scratch (f16 activations, expert grouping, dense work items)
  void *p_iq16, *p_ik16, *p_iv16, *p_ob16, *p_h16, *p_act16, *p_qn16;
  float* p_rn;
  fs::MoeWs mws{};
  int *dn_nitems, *dn_ie, *dn_is, *dn_in;
  std::vector<int> dn_host;  // kept alive for the async copy
  int moe_max_items = 0;
  // BF16 WMMA prefill (prefill_bf16.hpp): terms of the activation split, the
  // split planes of the running GEMM input ([terms][U][<= 3072] BF16) and the
  // expert activations ([terms][U * 8][1152]); null without BF16 layers.
  static constexpr int pf_terms = 2;  // user decision 2026-11-29 (I9-DESIGN.md)
  void* p_bpl = nullptr;
  void* p_bpl_k = nullptr;  // the k and v inputs' planes (global visits)
  void* p_bpl_v = nullptr;
  void* p_apl = nullptr;
  // F16 copies of the F32 loop-controller and router weights for the decode
  // GEMVs (half the bytes; INKLING2_CTL_F32=1 keeps F32). Prefill keeps using
  // the F32 originals.
  bool ctl_half = true;
  float* d_moe_part = nullptr;

  // ---- per-session LoRA (Engine::ConfigureLora) ----
  // Sessions attach deltas only to their own rows. An adapted expert needs
  // separate gate/up, activation and down steps; an adapted head adds its
  // delta before softcap. The resident bank fixes those output sites.
  std::unique_ptr<const LoraDevice> lora;
  adapt::ProjectionTerms head_terms;
  LoraDevice::Workspace main_terms, decode_terms;
  float* lt_s = nullptr;   // delta scratch of the main stream
  float* lt_ds = nullptr;  // the same for ds
  /// Adapted experts: tokens of one chunk, and its buffers.
  static constexpr int kLoraExpertRows = 64;
  float* lgu = nullptr;    // [rows * 8][2 ff]
  float* lact = nullptr;   // [rows * 8][ff]
  float* lye = nullptr;    // [rows * 8][2304]
  float* lmoe = nullptr;   // prefill: [U][2304] combined rows
  int* loff = nullptr;     // [129]
  int* lsorted = nullptr;  // [rows * 8]
  fs::MoeGroups lgroups{};
  /// A pass's sessions: rows [previous end_row, end_row) belong to
  /// `session` (end_row may exceed the pass's rows).
  using LoraPass = std::span<const LoraSpan>;
  std::vector<LoraSpan> dpass;
  std::span<Session* const> decode_sessions;
  LoraPass DPass() const {
    return std::span(dpass).first(decode_sessions.size());
  }
  // Keep the base kernel arithmetic of contiguous plain rows in a mixed pass.
  template<class UsesSplit, class Visit>
  void VisitRows(UsesSplit split, Visit visit) {
    int begin = 0, end = 0;
    bool active = false;
    for (std::size_t i = 0; i < decode_sessions.size(); ++i) {
      const bool next = split(*decode_sessions[i]);
      if (next != active) {
        if (end > begin)
          visit(begin, end - begin, active);
        begin = end;
        active = next;
      }
      end = static_cast<int>(dpass[i].end_row);
    }
    if (nb > begin)
      visit(begin, nb - begin, active);
  }
  std::array<const Session*, dsp::kHeadSessions> draft_sessions{};
  static LoraSpan SessionSpan(unsigned end, const Session* session) {
    return {end, session
                     ? static_cast<const LoraWord*>(session->lora_words_.get())
                     : nullptr};
  }
  struct Operand {
    const float* x;
    float* y;
    int stride;
    int cols{};
    const int* colmap{};
  };
  template<std::size_t N>
  void Project(const adapt::ProjectionTerms& site, hipStream_t st,
               LoraPass spans, unsigned ldx, unsigned rows,
               const Operand (&columns)[N], LoraRows map = {},
               unsigned first = 0, unsigned per_row = 1) {
    std::array<adapt::TermOperand, N> views;
    for (std::size_t i = 0; i < N; ++i) {
      const auto& col = columns[i];
      views[i] = {{col.x, nullptr},
                  {col.y, static_cast<unsigned>(col.stride),
                   static_cast<unsigned>(col.cols), col.colmap, 0}};
    }
    site.Run(lora.get(), st == s ? main_terms : decode_terms, st,
             st == s ? lt_s : lt_ds, ldx, rows, views, map, spans, first,
             per_row);
  }
  template<bool Down, bool Bf>
  void ExpertMatrix(const LayerWeights& w, const LayerFast& f, hipStream_t s,
                    const float* input, float* output, int n,
                    const fs::MoeGroups& group, const int* sorted,
                    const int* offsets) {
    const int k = cfg->n_expert_used, experts = cfg->n_expert,
              ff = cfg->n_ff_expert;
    const auto& t = Down ? w.ffn_down_exps : w.ffn_gate_up_exps;
    const auto& sc = Down ? w.ffn_down_scale : w.ffn_gate_up_scale;
    const int rows = Down ? kEmbd : 2 * ff, cols = Down ? ff : kEmbd;
    const auto* scale = sc ? DF(sc) : nullptr;
    if constexpr (Bf) {
      const auto& g = group;
      fs::MoeGemvBf16(
          s, D(t), rows, cols, scale, input, cols, Down ? 0 : k,
          {g.sorted, g.ue, g.ub, g.un, g.nd}, std::min(experts, n * k), output,
          rows, f.bmx ? D(Down ? w.ffn_down_mx : w.ffn_gate_up_mx) : nullptr);
    } else
      kk::MoeGemm(s, static_cast<int>(t.type), D(t), rows, cols, experts, scale,
                  input, cols, Down ? 0 : k, sorted, offsets, output, rows,
                  n * k);
  }

  struct ExpertChunk {
    Impl& e;
    hipStream_t s;
    const LayerWeights& w;
    const LayerFast& f;
    const float* x;
    const int* ids;
    const float* wts;
    float* out;
    LoraPass pass;
    unsigned first;
    int n, k, ff, experts;
    int pairs() const { return n * k; }
    template<bool Grouped>
    void route() {
      if constexpr (Grouped)
        fs::MoeRouteGroup(s, ids, pairs(), e.lgroups);
      else
        fs::RouteBuild(s, ids, pairs(), experts, e.loff, e.lsorted);
    }
    template<bool Down, bool Bf>
    void matrix() {
      e.ExpertMatrix<Down, Bf>(w, f, s, Down ? e.lact : x, Down ? e.lye : e.lgu,
                               n, e.lgroups, e.lsorted, e.loff);
    }
    template<bool Down>
    void terms() {
      e.Project(
          Down ? f.expert_down : f.expert_gate, s, pass, Down ? ff : kEmbd,
          pairs(),
          {{Down ? e.lact : x, Down ? e.lye : e.lgu, Down ? kEmbd : 2 * ff}},
          LoraRows{.ids = ids, .x_div = Down ? 1U : static_cast<unsigned>(k)},
          first, k);
    }
    void situ() {
      kk::Situ(s, e.lgu, e.lact, ff, pairs(), e.cfg->situ_beta,
               e.cfg->situ_linear_beta);
    }
    void combine() { kk::MoeCombine(s, e.lye, wts, out, kEmbd, n, k); }
  };
  void BindExpertChunk(LayerFast& f) {
    using namespace core::plan;
    using C = ExpertChunk;
    static const KernelTable kernels{
        {"Group", FamilyKernel<C, &C::route<true>>},
        {"Sort", FamilyKernel<C, &C::route<false>>},
        {"BfGate", FamilyKernel<C, &C::matrix<false, true>>},
        {"Gate", FamilyKernel<C, &C::matrix<false, false>>},
        {"BfDown", FamilyKernel<C, &C::matrix<true, true>>},
        {"Down", FamilyKernel<C, &C::matrix<true, false>>},
        {"GateTerms", FamilyKernel<C, &C::terms<false>>},
        {"DownTerms", FamilyKernel<C, &C::terms<true>>},
        {"Situ", FamilyKernel<C, &C::situ>},
        {"Combine", FamilyKernel<C, &C::combine>}};
    f.adapted_experts =
        BuildPlan(AdaptedExpertList(f.bmoe, !f.expert_gate.empty(),
                                    !f.expert_down.empty()),
                  kernels);
  }
  void ExpertProjections(hipStream_t st, const LayerWeights& w,
                         const LayerFast& f, const float* x, const int* ids,
                         const float* wts, int n, float* out, LoraPass pass,
                         unsigned first = 0) {
    const int k = cfg->n_expert_used;
    for (int row = 0; row < n; row += kLoraExpertRows) {
      const auto a = static_cast<std::size_t>(row);
      ExpertChunk frame{*this,
                        st,
                        w,
                        f,
                        x + a * kEmbd,
                        ids + a * k,
                        wts + a * k,
                        out + a * kEmbd,
                        pass,
                        first + row,
                        std::min(kLoraExpertRows, n - row),
                        k,
                        static_cast<int>(cfg->n_ff_expert),
                        static_cast<int>(cfg->n_expert)};
      core::plan::ExecutePlan(f.adapted_experts, &frame);
    }
  }
  void InitLora() {
    using R = adapt::MatrixRole;
    main_terms = lora->MakeWorkspace();
    decode_terms = lora->MakeWorkspace();
    lt_s = NewBuf(lora->ScratchFloats());
    lt_ds = NewBuf(lora->ScratchFloats());
    head_terms.Bind(*lora, adapt::kGlobalLayer, {R::kOutputHead});
    bool experts = false;
    for (unsigned il = 0; il < cfg->n_phys; ++il) {
      auto& f = lf[il];
      f.inputs.Bind(*lora, il, {R::kAttnQ, R::kAttnGate, R::kAttnK, R::kAttnV});
      f.output.Bind(*lora, il, {R::kAttnOut});
      f.expert_gate.Bind(*lora, il, {R::kExpertGateUp});
      f.expert_down.Bind(*lora, il, {R::kExpertDown});
      if (f.expert_terms())
        BindExpertChunk(f);
      experts |= f.expert_terms();
    }
    if (!experts)
      return;
    const auto pairs =
        static_cast<std::size_t>(kLoraExpertRows) * cfg->n_expert_used;
    const auto ff = static_cast<std::size_t>(cfg->n_ff_expert);
    lgu = NewBuf(pairs * 2 * ff);
    lact = NewBuf(pairs * ff);
    lye = NewBuf(pairs * kEmbd);
    lmoe = NewBuf(static_cast<std::size_t>(U) * kEmbd);
    loff = NewInts(cfg->n_expert + 1);
    lsorted = NewInts(pairs);
    lgroups.sorted = NewInts(pairs);
    lgroups.ue = NewInts(cfg->n_expert);
    lgroups.ub = NewInts(cfg->n_expert);
    lgroups.un = NewInts(cfg->n_expert);
    lgroups.nd = NewInts(1);
    lgroups.qx = NewRaw(pairs * fs::kMoeQuantBytes);
  }
  /// The DSpark proposal head reads the target head's rows: each proposing
  /// session's head delta applies to them (Drafter::SetHeadDelta).
  void ShareDraftHeadLora() {
    if (!dsp || head_terms.empty())
      return;
    dsp->SetHeadDelta([this](hipStream_t st, std::size_t g, const float* x,
                             float* y, int rows, int cols,
                             const std::int32_t* map) {
      const LoraSpan span = SessionSpan(rows, draft_sessions[g]);
      Project(head_terms, st, {&span, 1}, kEmbd, rows,
              {{x, y, cols, cols, map}});
    });
  }
  std::map<const void*, void*> half_of;
  const void* HW(const TensorRef& t) const {
    if (!ctl_half)
      return dw.Ptr(t);
    return half_of.at(t.data);
  }
  /// k-interleaved BF16 copy of a controller gain/forget matrix [2304][64]
  /// (prefill apply + norm).
  std::map<const void*, void*> k4_of;
  const void* HW4(const TensorRef& t) const { return k4_of.at(t.data); }
  void MakeK4(const TensorRef& t) {
    if (t.size_bytes == 0 || k4_of.count(t.data))
      return;
    void* d = AllocDevice(t.size_bytes / 2, "ctl k4 weights");
    scratch_allocs.push_back(d);
    fs::CtlWeightsK4(s, DF(t), d, static_cast<int>(t.ne[1]));
    k4_of[t.data] = d;
  }
  /// BF16 copy of a BF16-exact F32 tensor on the device: the same values in
  /// half the bytes, without reading back from the host mapping.
  void MakeHalf(const TensorRef& t) {
    if (t.size_bytes == 0 || half_of.count(t.data))
      return;
    const std::size_t n = t.size_bytes / 4;
    void* d = AllocDevice(n * 2, "f16 weights");
    scratch_allocs.push_back(d);
    fs::F32ToBf16(s, DF(t), d, n);
    half_of[t.data] = d;
  }
  struct GraphKey {
    int context, rows;
    bool verify, multiple, prefetch;
    auto operator<=>(const GraphKey&) const = default;
  };
  std::map<GraphKey, hipGraphExec_t> graphs;
  // Verification steps (one session, consecutive positions): keyed like
  // `graphs`; the conv kernels read in-step history and capture their inputs.
  std::map<GraphKey, hipGraphExec_t> vgraphs;
  bool verify_mode = false;
  // all rows of the verification are one session's (else several sessions'
  // rows, each run through the per-row attention kernel)
  bool verify_one_session = true;
  float* d_vcap = nullptr;  // [48][kVerifyRows][6656] conv inputs of a step
  // device argmax and GPU linear sampler workspaces
  float* d_amax_ws = nullptr;
  int* d_amax = nullptr;
  // Pinned host buffers: long-term pinned anonymous pages registered with
  // HIP (kept out of compaction), else hipHostMalloc (hip::HostAllocations).
  // Read and written only through hipMemcpyAsync.
  ::gufo::hip::HostAllocations host_pinned;
  int* h_amax = nullptr;  // pinned
  float* h_rows =
      nullptr;  // pinned [decode_rows][vocab]: a verification's logits
  float* d_ls_temp = nullptr;
  float* d_ls_minp = nullptr;
  double* d_ls_u = nullptr;
  double* d_ls_ws = nullptr;
  int* d_ls_out = nullptr;
  float* h_ls_temp = nullptr;  // pinned
  float* h_ls_minp = nullptr;  // pinned
  double* h_ls_u = nullptr;    // pinned
  int* h_ls_out = nullptr;     // pinned
  /// The verification capture of slot `slot_idx` (null outside verification).
  float* VCap(int slot_idx) const {
    return verify_mode ? d_vcap + static_cast<std::size_t>(slot_idx) *
                                      kConvChannels * fs::kVerifyRows
                       : nullptr;
  }
  /// Each verification row's index within its session's rows (d_step's third
  /// plane; null outside verification).
  const int* VRows() const {
    return verify_mode ? d_step + 2 * decode_rows : nullptr;
  }
  std::set<GraphKey> failed_graphs;  // keys whose capture failed: those steps
                                     // run eagerly, no retry
  float *d_cur, *d_prelude, *d_bankout, *d_msgs, *d_mixed, *d_ctl, *d_in,
      *d_g64, *d_proj, *d_sink, *d_dyn, *d_ob, *d_ao, *d_h, *d_mixf, *d_hn,
      *d_moe, *d_rlog, *d_wts8, *d_act8, *d_ws_o, *d_ws_m, *d_ws_l;
  int decode_rows{};
  std::vector<std::int32_t> step_rows;
  static constexpr int kMsgInvTokens = 1024;
  // A visit of a longer ubatch also checks for cancellation between its
  // attention and expert halves: a pass then stops as soon as one of this
  // width does.
  static constexpr int kMidVisitCancelTokens = 2048;
  // From this ubatch size the loop controllers' apply also normalises the rows
  // (fewer bytes moved); below it the separate kernels have more blocks
  // (measured: pp64 -1%, pp256 equal, pp512 +0.7%).
  static constexpr int kFusedCtlNormTokens = 512;
  static constexpr int kWideTileTokens =
      256;  // ubatches at least this long use 128-token GEMM tiles
  // token strides (floats) of the decode buffers
  static constexpr int kSIn = 3 * kEmbd;   // d_in, d_mixed
  static constexpr int kSCtl = 4 * kEmbd;  // d_ctl, d_msgs
  static constexpr int kSProj = 8576;      // d_proj
  static constexpr std::size_t kMaxSplit = 256;
  int nb = 1;  // tokens of the decode step being built
  float* d_blk[16];
  int nblk_alloc = 0;
  int* d_ids8;
  fs::MoeGroups d_groups{};  // wide steps: pairs grouped by expert
  void* d_qa = nullptr;      // wide steps: quantized GEMV inputs
  float* d_qs = nullptr;
  int* d_step;  // {token, position, row within its session}
  unsigned* d_counter;
  unsigned* d_ccnt;     // fused controller apply + norm: [decode_rows][4]
  unsigned* d_moe_cnt;  // fused expert gate/up + down: [2][decode_rows * 8]
  fs::SlotEntry* d_tbl;
  const float* d_states[16];
  int d_ns = 0;
  // ---- layered prefill (spill/restore of the transient activations
  // around a yield) ----
  std::span<const InputRows>
      input_rows;  // set by Forward (under the engine mutex)
  struct YieldRun {
    const PrefillYield* spec = nullptr;
    std::unique_lock<std::mutex>* lock = nullptr;
    std::size_t total =
        0;  // visit units of the whole Forward call (48 per ubatch)
    std::size_t done = 0;
    std::size_t k = 1;       // next group boundary index
    std::size_t checks = 0;  // cancellation points passed
  };
  // The cancellable pass that is running (Ubatch), for the cancellation point
  // inside a visit.
  YieldRun* run = nullptr;
  /// A cancellation point. Kernels run far behind their launches (a pass is
  /// queued in a few milliseconds): the launches stay one point ahead of the
  /// device, so a cancellation stops the pass within about two points. The
  /// device stays busy; the arithmetic is unchanged.
  void CancelPoint(YieldRun* y) {
    if (y == nullptr || y->spec == nullptr || !y->spec->cancelled)
      return;
    ++y->checks;
    Check(hipEventRecord(ev_visit[y->checks & 1], s), "visit event");
    if (y->checks >= 2)
      Check(hipEventSynchronize(ev_visit[(y->checks - 1) & 1]), "visit wait");
    bool stop = true;
    try {
      stop = y->spec->cancelled();
    } catch (...) {
    }
    if (stop) {
      // No queued work of this pass may outlive it: the next Forward reuses
      // the scratch (both streams).
      Check(hipStreamSynchronize(s), "cancel sync");
      Check(hipStreamSynchronize(ps), "cancel sync");
      throw PrefillCancelled();
    }
  }
  // Live between two visits of a ubatch: cur, prelude, bankout, blocks[6],
  // bank[4]. Only a yield to another session spills them, so the area exists
  // from the first one (Engine::ReserveYieldSpill makes it at load).
  float* spill_buf[13] = {};
  void EnsureSpill() {
    if (spill_buf[0] != nullptr)
      return;
    const std::shared_lock<std::shared_mutex> gate(CaptureGate());
    for (auto& b : spill_buf)
      b = NewBuf(static_cast<std::size_t>(U) * kEmbd);
  }
  float** LiveBufs(float** out) {
    int n = 0;
    out[n++] = cur;
    out[n++] = prelude;
    out[n++] = bankout;
    for (auto* b : blocks)
      out[n++] = b;
    for (auto* b : bank)
      out[n++] = b;
    return out;
  }
  void Spill() {
    EnsureSpill();
    float* live[13];
    LiveBufs(live);
    const std::size_t rows = static_cast<std::size_t>(T) * kEmbd * 4;
    for (int i = 0; i < 13; ++i)
      Check(hipMemcpyAsync(spill_buf[i], live[i], rows, hipMemcpyDeviceToDevice,
                           s),
            "spill");
  }
  void Unspill() {
    float* live[13];
    LiveBufs(live);
    const std::size_t rows = static_cast<std::size_t>(T) * kEmbd * 4;
    for (int i = 0; i < 13; ++i)
      Check(hipMemcpyAsync(live[i], spill_buf[i], rows, hipMemcpyDeviceToDevice,
                           s),
            "unspill");
  }
  /// Called after every visit unit; yields at the group boundaries. `mid`:
  /// transient activations are live (inside a ubatch), so they are spilled
  /// around the yield.
  /// Returns true when it yielded (other sessions may then have used every
  /// scratch buffer that is not spilled).
  bool MaybeYield(YieldRun* y, bool mid) {
    if (y == nullptr || y->spec == nullptr)
      return false;
    ++y->done;
    CancelPoint(y);
    const std::size_t g = y->spec->groups;
    if (!y->spec->yield || g < 2 || y->done >= y->total || y->k >= g)
      return false;
    if (y->done < (y->k * y->total + g - 1) / g)
      return false;
    while (y->k < g && (y->k * y->total + g - 1) / g <= y->done)
      ++y->k;
    const int saved_T = T, saved_pos0 = pos0, saved_nblocks = nblocks;
    auto* const saved_cps = ubatch_cps;
    ubatch_cps = nullptr;
    if (mid)
      Spill();
    // The decode graphs run on another (non-blocking) stream and share scratch
    // (expert routing, logits) with this stream: drain it before the lock is
    // released.
    Check(hipStreamSynchronize(s), "yield sync");
    Check(hipStreamSynchronize(ps), "yield sync");
    y->lock->unlock();  // the decode round of other sessions takes the engine
                        // mutex
    try {
      y->spec->yield();
    } catch (...) {
      y->lock->lock();
      ubatch_cps = saved_cps;
      throw;
    }
    y->lock->lock();
    T = saved_T;
    pos0 = saved_pos0;
    nblocks = saved_nblocks;
    ubatch_cps = saved_cps;
    run = y;
    if (mid) {
      Unspill();
      // The dense-GEMM work items are per ubatch and shared: another session's
      // Forward replaced them.
      UploadDenseItems();
    }
    return true;
  }
  // ---- end layered prefill ----

  float* NewBuf(std::size_t floats) {
    auto* p = static_cast<float*>(AllocDevice(floats * 4, "scratch"));
    scratch_allocs.push_back(p);
    return p;
  }
  void* NewRaw(std::size_t bytes) {
    void* p = AllocDevice(bytes, "scratch");
    scratch_allocs.push_back(p);
    return p;
  }
  int* NewInts(std::size_t n) {
    auto* p = static_cast<int*>(AllocDevice(n * 4, "scratch"));
    scratch_allocs.push_back(p);
    return p;
  }

  /// Destroys every captured decode and verification graph; later steps
  /// capture them again.
  void DropGraphs() {
    for (auto& g : graphs)
      (void)hipGraphExecDestroy(g.second);
    graphs.clear();
    for (auto& g : vgraphs)
      (void)hipGraphExecDestroy(g.second);
    vgraphs.clear();
    failed_graphs.clear();
  }

  ~Impl() {
    for (auto& g : graphs)
      (void)hipGraphExecDestroy(g.second);
    for (auto& g : vgraphs)
      (void)hipGraphExecDestroy(g.second);
    // drain copies into the pinned buffers (a step that threw before its
    // sync) before host_pinned releases them below
    for (hipStream_t st : {ds, ps, dps})
      if (st)
        (void)hipStreamSynchronize(st);
    if (ds)
      (void)hipStreamDestroy(ds);
    if (ps)
      (void)hipStreamDestroy(ps);
    if (dps)
      (void)hipStreamDestroy(dps);
    for (hipEvent_t e : {ev_pf, ev_pfj})
      if (e)
        (void)hipEventDestroy(e);
    host_pinned.Reset();  // the streams above are drained or destroyed
    if (ev_fork)
      (void)hipEventDestroy(ev_fork);
    if (ev_join)
      (void)hipEventDestroy(ev_join);
    for (hipEvent_t e : {ev_visit[0], ev_visit[1]})
      if (e)
        (void)hipEventDestroy(e);
    for (void* p : scratch_allocs)
      (void)hipFree(p);
    if (kvarn_ws != nullptr)
      (void)hipFree(kvarn_ws);
  }

  void Init(Engine* e) {
    eng = e;
    cfg = &e->weights_.config;
    w = &e->weights_;
    U = static_cast<int>(e->ubatch_);
    decode_rows = static_cast<int>(
        std::max(e->capacities_.batch, Engine::kMaxVerifyRows));
    step_rows.resize(3 * decode_rows);
    const std::size_t u = static_cast<std::size_t>(U);
    cur = NewBuf(u * kEmbd);
    cp_conv = NewBuf(Engine::kMaxPassCheckpoints * kCpConvFloats);
    prelude = NewBuf(u * kEmbd);
    bankout = NewBuf(u * kEmbd);
    for (auto& b : blocks)
      b = NewBuf(u * kEmbd);
    for (auto& b : bank)
      b = NewBuf(u * kEmbd);
    mixed = NewBuf(u * 3 * kEmbd);
    for (auto& b : ctl)
      b = NewBuf(u * kEmbd);
    for (auto& b : in)
      b = NewBuf(u * kEmbd);
    msgs = NewBuf(u * 4 * kEmbd);
    msgs_next = NewBuf(u * 4 * kEmbd);
    minv[0] = NewBuf(u * 4);
    minv[1] = NewBuf(u * 4);
    xinv = NewBuf(u * 3);
    gate64 = NewBuf(u * 64 * 3);
    Qb = NewBuf(u * kQ);
    Kb = NewBuf(u * kKV);
    Vb = NewBuf(u * kKV);
    Rb = NewBuf(u * kRel);
    Gb = NewBuf(u * kQ);
    Sb = NewBuf(u * 24);
    Ob = NewBuf(u * kQ);
    AOp = NewBuf(u * kEmbd);
    AO = NewBuf(u * kEmbd);
    h = NewBuf(u * kEmbd);
    hn = NewBuf(u * kEmbd);
    mixf = NewBuf(u * kEmbd);
    rlog = NewBuf(u * 128);
    wts = NewBuf(u * 8);
    dynK = NewBuf(u * 32);
    dynV = NewBuf(u * 32);
    ye = NewBuf(u * 8 * kEmbd);
    ids_d = NewInts(u * 8);
    tok_d = NewInts(u);
    off_d = NewInts(129);
    sorted_d = NewInts(u * 8);
    logits_d =
        NewBuf(static_cast<std::size_t>(std::max(kLogitChunk, decode_rows)) *
               cfg->n_vocab_text);
    // message queries of the core layers, [4][2304] each, one core layer after
    // the other (a decode pass mixes all of them in one launch)
    msgq_all = NewBuf(static_cast<std::size_t>(cfg->CoreLen()) * 4 * kEmbd);
    if (IsKvarn(e->kv_))
      kvarn_staging = static_cast<__half*>(
          NewRaw(fs::kKvarnStagingHalves * sizeof(__half)));
    for (std::uint32_t il = cfg->core_start; il < cfg->core_end; ++il) {
      float* q =
          msgq_all + static_cast<std::size_t>(il - cfg->core_start) * 4 * kEmbd;
      msgq[il] = q;
      for (int st = 0; st < kStreams; ++st)
        Check(hipMemcpy(q + st * kEmbd, dw.Ptr(w->layers[il].msg_query[st]),
                        kEmbd * 4, hipMemcpyDeviceToDevice),
              "msg query copy");
    }
    InitDecode();
    BindRowOutputs();
    PreparePlans();
  }

  static_assert(fs::kPlanMxfp8 == static_cast<int>(kMxfp8E4m3) &&
                fs::kPlanMoeQ8 == fs::kFmtQ8 &&
                fs::kPlanMoeNvfp4 == fs::kFmtNvfp4 &&
                fs::kPlanQ8_0 == kk::kTQ8_0 && fs::kPlanBF16 == kk::kTBF16 &&
                fs::kPlanNvfp4 == kk::kTNVFP4 && fs::kPlanF32 == kk::kTF32 &&
                fs::kPlanF16 == kk::kTF16);
  /// The decode kernels of every layer, from the bound tensor types.
  static fs::DecodePlan PlanOf(const Inkling2Weights& wt) {
    std::array<fs::LayerTypes, 24> t{};
    const auto ty = [](const TensorRef& r) {
      return r ? static_cast<int>(r.type) : fs::kPlanNone;
    };
    for (std::size_t il = 0; il < t.size(); ++il) {
      const LayerWeights& L = wt.layers[il];
      t[il] = {.global = L.is_global,
               .q = ty(L.attn_q),
               .k = ty(L.attn_k),
               .v = ty(L.attn_v),
               .gate = ty(L.attn_gate),
               .rel = ty(L.attn_rel),
               .out = ty(L.attn_output),
               .sink = ty(L.attn_sink_proj),
               .kconv = ty(L.attn_k_conv_proj),
               .vconv = ty(L.attn_v_conv_proj),
               .gate_up = ty(L.ffn_gate_up_exps),
               .down = ty(L.ffn_down_exps)};
    }
    return fs::PlanDecode(t, ty(wt.output), static_cast<int>(wt.config.n_embd),
                          static_cast<int>(wt.config.n_ff_expert));
  }

  void InitDecode() {
    {
      const std::size_t u = static_cast<std::size_t>(U);
      p_iq16 = NewRaw(u * kEmbd * 2);
      p_ik16 = NewRaw(u * kEmbd * 2);
      p_iv16 = NewRaw(u * kEmbd * 2);
      p_ob16 = NewRaw(u * kQ * 2);
      p_h16 = NewRaw(u * kEmbd * 2);
      p_act16 = NewRaw(u * 8 * 1152 * 2);
      p_qn16 = NewRaw(u * kQ * 2);
      p_rn = NewBuf(u * kRel);
      moe_max_items = static_cast<int>(u * 8 / 32 + 128 + 8);
      mws.cnt = NewInts(128);
      mws.goff = NewInts(129);
      mws.fill = NewInts(128);
      mws.nitems = NewInts(1);
      mws.item_e = NewInts(moe_max_items);
      mws.item_start = NewInts(moe_max_items);
      mws.item_n = NewInts(moe_max_items);
      mws.postok = NewInts(u * 8);
      mws.pair = NewInts(u * 8);
      mws.posw = NewBuf(u * 8);
      dn_nitems = NewInts(1);
      dn_ie = NewInts(u / 64 + 2);
      dn_is = NewInts(u / 64 + 2);
      dn_in = NewInts(u / 64 + 2);
    }
    // Decode reads the router and loop-controller weights as BF16 when that
    // loses nothing (checkpoints store them in BF16; the GGUF widens them to
    // F32), otherwise as F32. Checked on the device so the host mapping is not
    // faulted back in.
    {
      unsigned* d_non_exact = reinterpret_cast<unsigned*>(NewInts(1));
      Check(hipMemsetAsync(d_non_exact, 0, sizeof(unsigned), s), "bf16 flag");
      auto check_t = [&](const TensorRef& t) {
        if (t.size_bytes == 0)
          return;
        if (static_cast<int>(t.type) != kk::kTF32) {
          ctl_half = false;
          return;
        }
        fs::CheckBf16Exact(s, DF(t), t.size_bytes / 4, d_non_exact);
      };
      for (std::uint32_t il = 0; il < 24 && ctl_half; ++il) {
        const LayerWeights& L = w->layers[il];
        check_t(L.ffn_gate_inp);
        for (const auto& c : L.loop) {
          check_t(c.down);
          check_t(c.gain);
          check_t(c.forget);
        }
      }
      if (ctl_half) {
        unsigned non_exact = 0;
        Check(hipMemcpyAsync(&non_exact, d_non_exact, sizeof(unsigned),
                             hipMemcpyDeviceToHost, s),
              "bf16 flag");
        Check(hipStreamSynchronize(s), "bf16 flag");
        if (non_exact != 0)
          ctl_half = false;
      }
    }
    if (ctl_half) {
      for (std::uint32_t il = 0; il < 24; ++il) {
        const LayerWeights& L = w->layers[il];
        MakeHalf(L.ffn_gate_inp);
        for (const auto& c : L.loop) {
          MakeHalf(c.down);
          MakeHalf(c.gain);
          MakeHalf(c.forget);
          MakeK4(c.gain);
          MakeK4(c.forget);
        }
      }
    }
    Check(hipStreamCreateWithFlags(&ds, hipStreamNonBlocking), "decode stream");
    Check(hipStreamCreateWithFlags(&ps, hipStreamNonBlocking), "side stream");
    Check(hipEventCreateWithFlags(&ev_fork, hipEventDisableTiming), "event");
    Check(hipStreamCreateWithFlags(&dps, hipStreamNonBlocking), "prefetch");
    Check(hipEventCreateWithFlags(&ev_pf, hipEventDisableTiming), "event");
    Check(hipEventCreateWithFlags(&ev_pfj, hipEventDisableTiming), "event");
    Check(hipEventCreateWithFlags(&ev_join, hipEventDisableTiming), "event");
    for (hipEvent_t* e : {&ev_visit[0], &ev_visit[1]})
      Check(hipEventCreateWithFlags(e, hipEventDisableTiming), "event");
    // Decode buffers are decode_rows tokens wide ([token][...]); a step of nb
    // tokens uses the first nb rows.
    const std::size_t B = decode_rows;
    d_cur = NewBuf(B * kEmbd);
    d_prelude = NewBuf(B * kEmbd);
    d_bankout = NewBuf(B * kEmbd);
    d_msgs = NewBuf(B * kSCtl * cfg->CoreLen());
    d_mixed = NewBuf(B * kSIn);
    d_ctl = NewBuf(B * kSCtl);
    d_in = NewBuf(B * kSIn);
    d_g64 = NewBuf(B * 4 * 64);
    d_proj = NewBuf(B * kSProj);
    d_sink = NewBuf(B * 24);
    d_dyn = NewBuf(B * 64);
    d_ob = NewBuf(B * kQ);
    d_ao = NewBuf(B * kEmbd);
    d_h = NewBuf(B * kEmbd);
    d_mixf = NewBuf(B * kEmbd);
    d_hn = NewBuf(B * kEmbd);
    d_moe = NewBuf(B * kEmbd);
    d_rlog = NewBuf(B * 128);
    d_wts8 = NewBuf(B * 8);
    d_act8 = NewBuf(B * 8 * 1152);
    // attention split workspaces: one launch's rows
    d_ws_o = NewBuf(kDecodeTile * kMaxSplit * 8 * 12 * 128);
    d_ws_m = NewBuf(kDecodeTile * kMaxSplit * 8 * 12);
    d_ws_l = NewBuf(kDecodeTile * kMaxSplit * 8 * 12);
    for (auto& b : d_blk)
      b = NewBuf(B * kEmbd);
    d_moe_part = NewBuf(B * 8 * kEmbd);
    d_ids8 = NewInts(B * 8);
    d_qa = NewRaw(B * 3 * fs::kQaBytesPerVector);
    d_qs = NewBuf(B * 3 * fs::kQsFloatsPerVector);
    d_groups.sorted = NewInts(B * 8);
    d_groups.ue = NewInts(128);
    d_groups.ub = NewInts(128);
    d_groups.un = NewInts(128);
    d_groups.nd = NewInts(1);
    d_groups.qx = NewRaw(B * 8 * fs::kMoeQuantBytes);
    d_step = NewInts(3 * B);  // tokens [B], positions [B], row in session [B]
    d_vcap =
        NewBuf(static_cast<std::size_t>(48) * kConvChannels * fs::kVerifyRows);
    d_feat = NewBuf(B * Drafter::kFeatureFloats);
    d_amax_ws = NewBuf(B * 64 * 2);
    d_amax = NewInts(B);
    Check(host_pinned.Allocate(&h_amax, B * sizeof(int)), "pinned");
    Check(host_pinned.Allocate(&h_rows, B * cfg->n_vocab_text * sizeof(float)),
          "pinned");
    d_ls_temp = NewBuf(B);
    d_ls_minp = NewBuf(B);
    d_ls_u = static_cast<double*>(AllocDevice(B * sizeof(double), "ls u"));
    scratch_allocs.push_back(d_ls_u);
    d_ls_ws =
        static_cast<double*>(AllocDevice(B * 129 * sizeof(double), "ls ws"));
    scratch_allocs.push_back(d_ls_ws);
    d_ls_out = NewInts(B);
    Check(host_pinned.Allocate(&h_ls_temp, B * sizeof(float)), "pinned");
    Check(host_pinned.Allocate(&h_ls_minp, B * sizeof(float)), "pinned");
    Check(host_pinned.Allocate(&h_ls_u, B * sizeof(double)), "pinned");
    Check(host_pinned.Allocate(&h_ls_out, B * sizeof(int)), "pinned");
    d_counter = reinterpret_cast<unsigned*>(NewInts(B));
    Check(hipMemset(d_counter, 0, B * 4), "counter");
    d_ccnt = reinterpret_cast<unsigned*>(NewInts(B * 4));
    Check(hipMemset(d_ccnt, 0, B * 4 * 4), "controller counters");
    d_moe_cnt = reinterpret_cast<unsigned*>(NewInts(2 * B * 8));
    Check(hipMemset(d_moe_cnt, 0, 2 * B * 8 * 4), "expert counters");
    d_tbl = static_cast<fs::SlotEntry*>(
        AllocDevice(B * 48 * sizeof(fs::SlotEntry), "slot table"));
    scratch_allocs.push_back(d_tbl);
    const int ff = static_cast<int>(cfg->n_ff_expert);
    const fs::DecodePlan plan = PlanOf(*w);
    for (std::uint32_t il = 0; il < 24; ++il) {
      const LayerWeights& L = w->layers[il];
      LayerFast& f = lf[il];
      const fs::LayerPlan& lp = plan.layer[il];
      static_cast<fs::LayerPlan&>(f) = lp;
      const TensorRef* matrices[]{
          &L.attn_q,           &L.attn_gate,        &L.attn_k,
          &L.attn_v,           &L.attn_rel,         &L.attn_sink_proj,
          &L.attn_k_conv_proj, &L.attn_v_conv_proj, &L.attn_output};
      for (unsigned j = 0; j < f.dense.size(); ++j)
        if (*matrices[j])
          f.dense[j].Bind(*matrices[j], D(*matrices[j]));
      // relative bias table: F32 [1024][16] -> f16 on device
      f.bt = AllocDevice(1024 * 16 * 2, "bias table");
      scratch_allocs.push_back(f.bt);
      fs::CvtF16(s, DF(L.attn_rel_bias), f.bt, 1024 * 16);
    }
    {
      // The MXFP8 kernels are exact only for non-NaN codes and exponents in
      // mxfp8.hpp's range (the converter guarantees both; another writer
      // might not).
      unsigned* d_bad = reinterpret_cast<unsigned*>(NewInts(1));
      Check(hipMemsetAsync(d_bad, 0, 4, s), "mxfp8 check");
      for (std::uint32_t il = 0; il < 24; ++il) {
        if (!lf[il].bmx)
          continue;
        const LayerWeights& L = w->layers[il];
        fs::CheckMx8(s, D(L.ffn_gate_up_exps), L.ffn_gate_up_exps.size_bytes,
                     D(L.ffn_gate_up_mx), L.ffn_gate_up_mx.size_bytes, d_bad);
        fs::CheckMx8(s, D(L.ffn_down_exps), L.ffn_down_exps.size_bytes,
                     D(L.ffn_down_mx), L.ffn_down_mx.size_bytes, d_bad);
      }
      unsigned bad = 0;
      Check(hipMemcpyAsync(&bad, d_bad, 4, hipMemcpyDeviceToHost, s),
            "mxfp8 check");
      Check(hipStreamSynchronize(s), "mxfp8 check");
      if (bad)
        throw std::runtime_error(
            std::string("inkling2: MXFP8 experts with ") +
            ((bad & 1u) ? "NaN codes" : "") +
            ((bad & 3u) == 3u ? " and " : "") +
            ((bad & 2u) ? "exponents outside 10..246" : ""));
    }
    for (std::uint32_t il = 0; il < 24; ++il) {
      const LayerWeights& L = w->layers[il];
      LayerFast& f = lf[il];
      if (!f.tiny)
        continue;
      auto make = [&](const TensorRef& t, int rows) {
        auto* d = static_cast<float*>(
            AllocDevice(64 * 2304 * sizeof(float), "padded weights"));
        scratch_allocs.push_back(d);
        fs::PadRowsToF32(s, D(t), static_cast<int>(t.type), rows, 64, 2304, d);
        return d;
      };
      f.sink_f = make(L.attn_sink_proj, 24);
      if (L.is_global) {
        f.kconv_f = make(L.attn_k_conv_proj, 32);
        f.vconv_f = make(L.attn_v_conv_proj, 32);
      }
      f.tiny_pad = true;
    }
    Check(hipStreamSynchronize(s), "init decode weights");
    head_matrix.Bind(w->output, D(w->output));
    if (std::ranges::any_of(lf, [](const LayerFast& f) {
          return f.bproj || f.boproj || f.bmoe;
        })) {
      const auto nt = static_cast<std::size_t>(pf_terms);
      const auto u = static_cast<std::size_t>(U);
      p_bpl = NewRaw(nt * u * kQ * 2);
      if (std::ranges::any_of(lf, [](const LayerFast& f) { return f.bproj; })) {
        p_bpl_k = NewRaw(nt * u * kEmbd * 2);
        p_bpl_v = NewRaw(nt * u * kEmbd * 2);
      }
      if (std::ranges::any_of(lf, [](const LayerFast& f) { return f.bmoe; }))
        p_apl = NewRaw(nt * u * 8 * 1152 * 2);
    }
    batch_ok = plan.batch_capable;
    // The generic expert kernels stage F32 gate/up and activation rows: a whole
    // ubatch of pairs when a layer's prefill takes them, else only a decode
    // step's (8 per row; the BF16 / MXFP8 decode experts take up to decode_rows
    // rows, their prefill runs through the WMMA planes).
    const bool generic_moe = std::ranges::any_of(
        lf, [](const LayerFast& f) { return f.moe < 0 && !f.bmoe; });
    const bool bf16_moe =
        std::ranges::any_of(lf, [](const LayerFast& f) { return f.bmoe; });
    const std::size_t pairs = generic_moe ? static_cast<std::size_t>(U) * 8
                              : bf16_moe
                                  ? static_cast<std::size_t>(decode_rows) * 8
                                  : 8;
    gu = NewBuf(pairs * 2 * static_cast<std::size_t>(ff));
    act = NewBuf(pairs * static_cast<std::size_t>(ff));
    moe = NewBuf((generic_moe ? static_cast<std::size_t>(U) : 1) * kEmbd);
  }

  // ---- helpers ----
  const void* D(const TensorRef& t) const { return dw.Ptr(t); }
  const float* DF(const TensorRef& t) const {
    return static_cast<const float*>(dw.Ptr(t));
  }

  /// Attention-residual mix of the ubatch's states with `nq` queries into out
  /// [T][nq][2304].
  void FMix(const kk::MixStates& st, const float* query, int nq, float* out,
            float* inv_out = nullptr) {
    kk::Mix(s, st, query, nq, kEmbd, T, out, cfg->rms_eps, inv_out);
  }

  kk::MixStates States(const float* last, int extra_blocks_from = 0) {
    kk::MixStates st{};
    for (int i = extra_blocks_from; i < nblocks; ++i)
      st.ptr[st.n++] = blocks[i];
    st.ptr[st.n++] = last;
    return st;
  }

  // Packed decode order is Q, gate, relative bias, K, V.
  static constexpr unsigned projection_order[]{0, 1, 4, 2, 3};
  static unsigned projection_input(unsigned j) {
    return j == 2 ? 1 : j == 3 ? 2 : 0;
  }
  struct VisitOperands {
    unsigned slot{};
    bool loop{}, global{};
    int ni{};
    const float* norm[3]{};
    const float* x[5]{};
    float* y[5]{};
    std::array<fs::TouchList, 3> prefetch;
    fs::ProjSpec q8{};
    fs::Bf16Gemv bf16{};
    fs::TinyJobs tiny{};
    fs::CtlJobs controller[2]{};
    fs::CtlPJobs prompt_controller[2]{};
    fs::NormJobs norms[2]{};
    fs::KvPrepArgs kv{};
    fs::AttnArgs attn{};
    fs::PrefillAttn prompt{};
    fs::Bf16WmmaMat prompt_projection[5]{};
  };
  struct PrefillLayer {
    Impl& e;
    Session& session;
    unsigned ip, slot;
    const LayerWeights& L;
    const LayerFast& F;
    const VisitOperands& visit;
    const float* msg;
    bool keep_kv, half_output;
    const LoraSpan table;

    float* history() const { return session.slots_[slot].conv; }
    unsigned input_index(unsigned j) const { return visit.ni == 3 ? j : 0; }
    const float* input(unsigned j) const { return e.in[input_index(j)]; }
    void* half_input(unsigned j) const {
      void* inputs[]{e.p_iq16, e.p_ik16, e.p_iv16};
      return inputs[input_index(j)];
    }
    fs::MixJob mix_job(const TensorRef& query) const {
      fs::MixJob m{};
      const auto st = e.States(e.cur);
      for (int j = 0; j < st.n; ++j)
        m.st[m.n++] = st.ptr[j];
      m.ntok = e.T;
      m.query = e.DF(query);
      return m;
    }
    void mix() {
      auto m = mix_job(L.attn_res_query);
      m.nq = L.is_global ? 3 : 1;
      for (int j = 0; j < m.nq; ++j) {
        m.outq[j] = e.in[j];
        m.outh[j] = F.proj ? half_input(j) : nullptr;
        m.nw[j] = visit.norm[j];
      }
      fs::Mix(e.s, m, e.cfg->rms_eps);
    }
    template<bool Ffn>
    void mix_states() {
      e.FMix(e.States(e.cur), e.DF(Ffn ? L.ffn_res_query : L.attn_res_query),
             Ffn || !L.is_global ? 1 : 3, Ffn ? e.mixf : e.mixed, e.xinv);
    }
    template<bool Ffn, bool Fuse>
    void controller() {
      auto cj = visit.prompt_controller[Ffn];
      for (int j = 0; j < cj.n; ++j) {
        const int stream = Ffn ? kStreamFfn : kStreamQ + j;
        const int source = L.is_global && !Ffn ? j : 0;
        auto& job = cj.j[j];
        if (!job.x)
          job.x = e.cur;
        job.msg = msg + stream * kEmbd;
        job.minv = e.msg_inv
                       ? e.msg_inv + static_cast<std::size_t>(stream) * e.T
                       : nullptr;
        job.xinv = e.xinv + static_cast<std::size_t>(source) * e.T;
        if constexpr (Fuse) {
          job.nw = Ffn ? visit.norms[1].w[0] : visit.norm[j];
          job.nout = Ffn ? e.h : (!L.is_global && j ? nullptr : e.in[j]);
          job.nout16 = Ffn ? e.p_h16 : half_input(j);
        }
      }
      fs::CtlPrefill(e.s, cj, e.T, e.cfg->rms_eps);
    }
    void rms(const core::plan::BoundLaunch& op) {
      auto j = op.shape.range;
      kk::RmsNorm(e.s, msg ? e.ctl[j] : e.cur, kEmbd, visit.norm[j],
                  F.proj && j && !L.is_global && !keep_kv ? nullptr : e.in[j],
                  kEmbd, kEmbd, e.T, e.cfg->rms_eps,
                  F.proj ? half_input(j) : nullptr);
    }
    hipStream_t stream(const core::plan::BoundLaunch& op) const {
      return op.lane == core::plan::Lane::kSide ? e.ps : e.s;
    }
    void dense(const core::plan::BoundLaunch& op) {
      const auto j = op.shape.range;
      const auto& m = F.dense[j];
      fs::GemmDense(stream(op), m.weight, m.rows, m.cols,
                    half_input(projection_input(j)), e.PromptOutput(j),
                    e.DenseItems());
    }
    void split(const core::plan::BoundLaunch& op) {
      const auto j = op.shape.range;
      fs::SplitBf16(e.s, input(j), kEmbd, e.T, kEmbd, pf_terms,
                    e.PromptPlanes(input_index(j)));
    }
    void multi() {
      fs::GemmBf16WmmaMulti(e.s, visit.prompt_projection, 5, kEmbd, pf_terms,
                            e.T);
    }
    void gemm(const core::plan::BoundLaunch& op) {
      auto j = op.shape.range;
      F.dense[j].Run(e.s, input(projection_input(j)), kEmbd, e.PromptOutput(j),
                     F.dense[j].rows, e.T);
    }
    template<bool Padded>
    void tiny(const core::plan::BoundLaunch& op) {
      auto j = op.shape.range;
      float* y[] = {e.Sb, e.dynK, e.dynV};
      const int rows = visit.tiny.rows[j];
      if constexpr (Padded) {
        const float* weight[]{F.sink_f, F.kconv_f, F.vconv_f};
        fs::SkinnyPrefill(stream(op), input(j), kEmbd, weight[j], rows, y[j],
                          rows, e.T);
      } else
        F.dense[5 + j].Run(e.s, input(j), kEmbd, y[j], rows, e.T);
    }
    void input_terms() {
      e.Project(F.inputs, e.s, {&table, 1}, kEmbd, e.T,
                {{input(0), e.Qb, kQ},
                 {input(0), e.Gb, kQ},
                 {input(1), e.Kb, kKV},
                 {input(2), e.Vb, kKV}});
    }
    void kv_pack() {
      auto& cache = session.slots_[slot];
      e.EnsureKvarnWorkspace(e.pos0 + e.T);
      fs::KvarnPack(e.s, cache.k, cache.v, cache.rec, e.KvarnWsK(),
                    e.KvarnWsV(), e.pos0, e.eng->kvarn_);
    }
    void attention() {
      auto& cache = session.slots_[slot];
      const bool compressed = L.is_global && IsKvarn(e.eng->kv_);
      auto pa = visit.prompt;
      pa.n = e.T;
      pa.pos0 = e.pos0;
      pa.cap = static_cast<int>(compressed ? e.kvarn_ws_rows : cache.rows);
      pa.kst = history() + kConvOffK * 3;
      pa.vst = history() + kConvOffV * 3;
      pa.kc = compressed ? e.KvarnWsK() : cache.k;
      pa.vc = compressed ? e.KvarnWsV() : cache.v;
      pa.out16 = half_output ? e.p_ob16 : nullptr;
      fs::AttnPrefill(e.s, pa);
    }
    void quantize() {
      auto first = static_cast<unsigned>(KvarnRecordRows(e.pos0)) + 1;
      const unsigned end =
          static_cast<unsigned>(KvarnRecordRows(e.pos0 + e.T)) + 1;
      for (; first < end; first += fs::kKvarnMaxJobs)
        fs::KvarnQuantizeGroups(e.s, e.KvarnWsK(), e.KvarnWsV(),
                                session.slots_[slot].rec, first,
                                std::min(fs::kKvarnMaxJobs, end - first),
                                e.eng->kvarn_, e.kvarn_staging);
    }
    void store() {
      auto& cache = session.slots_[slot];
      fs::KvarnStoreChunk(e.s, e.KvarnWsK(), e.KvarnWsV(), cache.k, cache.v,
                          e.pos0, e.pos0 + e.T);
    }
    const float* expert_rows{};
    static constexpr int offsets[]{kConvOffK, kConvOffV, kConvOffAttn,
                                   kConvOffFfn};
    const float* history_input(unsigned j) const {
      const float* x[]{e.Kb, e.Vb, e.AOp, expert_rows};
      return x[j];
    }
    template<bool Partial>
    void checkpoint(const core::plan::BoundLaunch& op) {
      if (!e.ubatch_cps)
        return;
      const auto j = op.shape.range;
      const int channel = offsets[j];
      for (const auto& cp : *e.ubatch_cps)
        if (cp.conv) {
          auto dst =
              cp.conv +
              (static_cast<std::size_t>(slot) * kConvChannels + channel) * 3;
          if constexpr (Partial)
            fs::MoeTailStateCapture(e.s, e.ye, history() + channel * 3, dst,
                                    cp.local_t, kEmbd);
          else
            kk::ConvStateCapture(e.s, history_input(j), history() + channel * 3,
                                 dst, cp.local_t, j < 2 ? kKV : kEmbd);
        }
    }
    void update(const core::plan::BoundLaunch& op) {
      const auto j = op.shape.range;
      kk::ConvStateUpdate(e.s, history_input(j), history() + 3 * offsets[j],
                          e.T, j < 2 ? kKV : kEmbd);
    }
    void output_dense() {
      fs::GemmDense(e.s, F.dense[8].weight, kEmbd, kQ, e.p_ob16, e.AOp,
                    e.DenseItems());
    }
    void output_planes() {
      fs::SplitBf16(e.s, e.Ob, kQ, e.T, kQ, pf_terms, e.p_bpl);
    }
    void output_wmma() {
      fs::GemmBf16Wmma(e.s, F.dense[8].weight, kEmbd, kQ, e.p_bpl, pf_terms,
                       e.T, e.AOp, kEmbd);
    }
    void output_gemm() { F.dense[8].Run(e.s, e.Ob, kQ, e.AOp, kEmbd, e.T); }
    void output_terms() {
      e.Project(F.output, e.s, {&table, 1}, kQ, e.T, {{e.Ob, e.AOp, kEmbd}});
    }
    void conv(const core::plan::BoundLaunch& op) {
      const auto ffn = op.shape.range;
      kk::Conv(e.s, ffn ? expert_rows : e.AOp,
               history() + 3 * (ffn ? kConvOffFfn : kConvOffAttn),
               e.DF(ffn ? L.ffn_post_conv : L.attn_post_conv), nullptr, e.AO,
               e.T, kEmbd, 128, 1.f / std::sqrt(5.f));
    }
    void save_block() {
      std::swap(e.cur, e.blocks[e.nblocks++]);
      std::swap(e.cur, e.AO);
    }
    void conv_add() {
      fs::ConvAdd(e.s, e.AOp, history() + 3 * kConvOffAttn,
                  e.DF(L.attn_post_conv), e.cur, e.T, kEmbd,
                  1.f / std::sqrt(5.f));
    }
    void cancel() {
      if (e.T > kMidVisitCancelTokens)
        e.CancelPoint(e.run);
    }
    void ffn_mix() {
      auto m = mix_job(L.ffn_res_query);
      m.nq = 1;
      m.outq[0] = e.h;
      m.outh[0] = F.moe >= 0 ? e.p_h16 : nullptr;
      m.nw[0] = e.DF(L.ffn_norm);
      fs::Mix(e.s, m, e.cfg->rms_eps);
    }
    void ffn_rms() {
      kk::RmsNorm(e.s, e.ctl[0], kEmbd, e.DF(L.ffn_norm), e.h, kEmbd, kEmbd,
                  e.T, e.cfg->rms_eps, F.moe >= 0 ? e.p_h16 : nullptr);
    }
    int used() const { return static_cast<int>(e.cfg->n_expert_used); }
    int experts() const { return static_cast<int>(e.cfg->n_expert); }
    int ff() const { return static_cast<int>(e.cfg->n_ff_expert); }
    int tile() const { return e.T >= 512 ? 128 : 32; }
    int items() const {
      return (e.T * used() + tile() - 1) / tile() + experts();
    }
    const float* scale(bool down) const {
      const auto& t = down ? L.ffn_down_scale : L.ffn_gate_up_scale;
      return t ? e.DF(t) : nullptr;
    }
    void router() {
      fs::RouterPrefill(e.s, e.HW(L.ffn_gate_inp), e.h, e.rlog, e.T,
                        e.ctl_half);
    }
    template<bool Fast>
    void topk() {
      if constexpr (Fast)
        fs::TopkPrefill(e.s, e.rlog, e.DF(L.exp_probs_b), e.ids_d, e.wts, e.T,
                        e.cfg->expert_weights_scale);
      else
        kk::RouterTopK(e.s, e.rlog, e.DF(L.exp_probs_b), e.ids_d, e.wts, e.T,
                       experts(), used(), e.cfg->expert_weights_scale);
    }
    void adapted() {
      e.ExpertProjections(e.s, L, F, e.h, e.ids_d, e.wts, e.T, e.lmoe,
                          {&table, 1});
      expert_rows = e.lmoe;
    }
    void route() {
      fs::MoeRoute(e.s, e.ids_d, e.wts, e.T * used(), tile(), e.mws);
    }
    void expert_planes() {
      fs::SplitBf16(e.s, e.h, kEmbd, e.T, kEmbd, pf_terms, e.p_bpl);
    }
    void gate() {
      fs::MoeGuPrefill(e.s, F.moe, tile(), e.D(L.ffn_gate_up_exps),
                       scale(false), e.p_h16, e.p_act16, e.mws, items(),
                       e.cfg->situ_beta, e.cfg->situ_linear_beta, ff());
    }
    void down() {
      fs::MoeDownPrefill(e.s, F.moe, tile(), e.D(L.ffn_down_exps), scale(true),
                         e.p_act16, e.ye, e.mws, items(), kEmbd);
    }
    void bf_gate() {
      fs::MoeGuBf16Wmma(
          e.s, e.D(L.ffn_gate_up_exps), F.bmx ? e.D(L.ffn_gate_up_mx) : nullptr,
          scale(false), e.p_bpl, e.T, pf_terms, e.mws, items(), tile(), e.p_apl,
          e.U * used(), e.cfg->situ_beta, e.cfg->situ_linear_beta);
    }
    void bf_down() {
      fs::MoeDownBf16Wmma(e.s, e.D(L.ffn_down_exps),
                          F.bmx ? e.D(L.ffn_down_mx) : nullptr, scale(true),
                          e.p_apl, e.U * used(), pf_terms, e.mws, items(),
                          tile(), e.ye);
    }
    void route_build() {
      fs::RouteBuild(e.s, e.ids_d, e.T * used(), experts(), e.off_d,
                     e.sorted_d);
    }
    template<bool Down>
    void expert_gemm() {
      e.ExpertMatrix<Down, false>(L, F, e.s, Down ? e.act : e.h,
                                  Down ? e.ye : e.gu, e.T, e.d_groups,
                                  e.sorted_d, e.off_d);
    }
    void situ() {
      kk::Situ(e.s, e.gu, e.act, ff(), e.T * used(), e.cfg->situ_beta,
               e.cfg->situ_linear_beta);
    }
    void combine() {
      kk::MoeCombine(e.s, e.ye, e.wts, e.moe, kEmbd, e.T, used());
      expert_rows = e.moe;
    }
    void tail() {
      fs::MoeTail(e.s, e.ye, history() + 3 * kConvOffFfn, e.DF(L.ffn_post_conv),
                  e.cur, e.T, kEmbd, 1.f / std::sqrt(5.f));
    }
    void add() { kk::Add(e.s, e.cur, e.AO, e.cur, e.T * kEmbd); }
  };

  /// Work items of a dense GEMM over the T tokens of the running ubatch (tiles
  /// of 64 tokens). Tokens per dense GEMM item: long ubatches use the 128-token
  /// kernel.
  int DenseTile() const { return T >= kWideTileTokens ? 128 : 64; }
  fs::GemmItems DenseItems() {
    const int tile = DenseTile();
    return {dn_nitems, dn_ie, dn_is, dn_in, (T + tile - 1) / tile, tile};
  }
  void UploadDenseItems() {
    const int tile = DenseTile();
    const int nt = (T + tile - 1) / tile;
    dn_host.assign(static_cast<std::size_t>(1 + 3 * (U / 64 + 2)), 0);
    const int stride = U / 64 + 2;
    dn_host[0] = nt;
    for (int i = 0; i < nt; ++i) {
      dn_host[1 + i] = 0;
      dn_host[1 + stride + i] = i * tile;
      dn_host[1 + 2 * stride + i] = std::min(tile, T - i * tile);
    }
    Check(
        hipMemcpyAsync(dn_nitems, dn_host.data(), 4, hipMemcpyHostToDevice, s),
        "items");
    Check(hipMemcpyAsync(dn_ie, dn_host.data() + 1, stride * 4,
                         hipMemcpyHostToDevice, s),
          "items");
    Check(hipMemcpyAsync(dn_is, dn_host.data() + 1 + stride, stride * 4,
                         hipMemcpyHostToDevice, s),
          "items");
    Check(hipMemcpyAsync(dn_in, dn_host.data() + 1 + 2 * stride, stride * 4,
                         hipMemcpyHostToDevice, s),
          "items");
  }

  // =============================================================================================
  // Decode (T = 1): the whole 48-visit step as one HIP graph per
  // attention-split bucket. All position / token / session state is read from
  // device memory (d_step, d_tbl).
  // =============================================================================================

  // Per-visit operands over stable decode scratch. The step supplies only
  // row extents, session tables, KV context and verification destinations.
  struct DecodeProgram {
    std::vector<core::plan::BoundLaunch> launches;
    std::vector<std::vector<core::plan::BoundLaunch>> experts, adapted_experts;
    std::vector<core::plan::BoundLaunch> head, adapted_head;
  };
  std::map<DecodeShape, DecodeProgram> decode_plans;
  unsigned decode_mask{};
  float* PromptOutput(unsigned j) const {
    float* outputs[]{Qb, Gb, Kb, Vb, Rb};
    return outputs[j];
  }
  void* PromptPlanes(unsigned input) const {
    void* planes[]{p_bpl, p_bpl_k, p_bpl_v};
    return planes[input];
  }
  VisitOperands MakeVisitOperands(unsigned visit) {
    VisitOperands v{};
    const auto ip = cfg->PhysOfVisit(visit);
    const auto slot = v.slot = cfg->VisitSlot(visit, ip);
    v.loop = slot != ip;
    const auto& l = w->layers[ip];
    const auto& f = lf[ip];
    v.global = l.is_global;
    v.ni = v.global || v.loop ? 3 : 1;
    const int offset[]{0, kQ, 2 * kQ, 2 * kQ + kRel, 2 * kQ + kRel + kKV};
    v.bf16.k = kEmbd;
    v.bf16.x = d_in;
    v.bf16.ldx = kSIn;
    for (unsigned j = 0; j < 5; ++j) {
      const auto projection = projection_order[j];
      const auto& m = f.dense[projection];
      const int in = v.ni == 3 ? projection_input(projection) : 0;
      v.x[j] = d_in + in * kEmbd;
      v.y[j] = d_proj + offset[j];
      v.q8.w[j] = m.weight;
      v.q8.m[j] = m.rows;
      v.q8.in[j] = in;
      v.bf16.m[v.bf16.n++] = {
          .w = m.weight, .rows = m.rows, .in = in, .y = v.y[j], .ys = kSProj};
      v.prompt_projection[j] = {m.weight, m.rows, PromptPlanes(in),
                                PromptOutput(projection), m.rows};
    }
    v.q8.n = 5;
    for (int j = 0; j < (v.global ? 3 : 1); ++j) {
      const auto& m = f.dense[5 + j];
      const int rows = j ? 32 : 24, stride = j ? 64 : 24;
      float* y = j ? d_dyn + (j - 1) * 32 : d_sink;
      const int in = v.ni == 3 ? j : 0;
      v.tiny.w[j] = m.weight;
      v.tiny.type[j] = m.type;
      v.tiny.x[j] = d_in + in * kEmbd;
      v.tiny.y[j] = y;
      v.tiny.rows[j] = rows;
      v.tiny.xs[j] = kSIn;
      v.tiny.ys[j] = stride;
      ++v.tiny.n;
      if (f.tiny && (f.proj || f.btiny)) {
        v.q8.tw[j] = m.weight;
        v.q8.ttype[j] = v.tiny.type[j];
        v.q8.trows[j] = rows;
        v.q8.tin[j] = in;
        v.q8.ty[j] = y;
        v.q8.tys[j] = stride;
        ++v.q8.tn;
        v.bf16.m[v.bf16.n++] = {
            .w = m.weight, .rows = rows, .in = in, .y = y, .ys = stride};
      }
    }
    for (int j = 0; j < 3; ++j)
      v.norm[j] = !v.global ? DF(l.attn_norm)
                            : DF(j == 0   ? l.attn_q_inp_norm
                                 : j == 1 ? l.attn_k_inp_norm
                                          : l.attn_v_inp_norm);
    for (int side = 0; side < 2; ++side) {
      auto& nj = v.norms[side];
      nj.n = side ? 1 : v.ni;
      auto& cj = v.controller[side];
      auto& pc = v.prompt_controller[side];
      cj.n = pc.n = side ? 1 : 3;
      for (int j = 0; j < nj.n; ++j) {
        nj.x[j] = v.loop ? d_ctl + j * kEmbd : d_cur;
        nj.w[j] = side ? DF(l.ffn_norm) : v.norm[j];
        nj.out[j] = side ? d_h : d_in + j * kEmbd;
        nj.xs[j] = v.loop ? kSCtl : kEmbd;
        nj.os[j] = side ? kEmbd : kSIn;
      }
      if (!v.loop)
        continue;
      for (int j = 0; j < cj.n; ++j) {
        const auto stream = side ? kStreamFfn : kStreamQ + j;
        const auto& c = l.loop[stream];
        auto& job = pc.j[j];
        const int source = side || !v.global ? 0 : j;
        job.x =
            side ? mixf : (l.attn_res_query ? mixed + source * kEmbd : nullptr);
        job.ldx = !side && l.attn_res_query && v.global ? 3 * kEmbd : kEmbd;
        job.ldm = 4 * kEmbd;
        job.g64 = gate64 + static_cast<std::size_t>(j) * U * 64;
        job.out = ctl[j];
        job.gain = HW(c.gain);
        job.forget = HW(c.forget);
        cj.x[j] =
            side ? d_mixf
                 : ((l.attn_res_query) ? d_mixed + (v.global ? j : 0) * kEmbd
                                       : d_cur);
        cj.msg[j] =
            d_msgs + std::size_t{ip - cfg->core_start} * kSCtl + stream * kEmbd;
        cj.down[j] = job.down = HW(c.down);
        cj.gain[j] = job.gain4 = ctl_half ? HW4(c.gain) : job.gain;
        cj.forget[j] = job.forget4 = ctl_half ? HW4(c.forget) : job.forget;
        cj.half = job.half = ctl_half;
        cj.g64[j] = d_g64 + j * 64;
        cj.out[j] = d_ctl + j * kEmbd;
        cj.xs[j] = side ? kEmbd : kSIn;
        cj.ms[j] = kSCtl * static_cast<int>(cfg->CoreLen());
        cj.gs[j] = 4 * 64;
        cj.os[j] = kSCtl;
      }
    }
    auto& pa = v.prompt;
    pa.kraw = Kb;
    pa.vraw = Vb;
    pa.kdyn = v.global ? dynK : nullptr;
    pa.vdyn = v.global ? dynV : nullptr;
    pa.q = Qb;
    pa.r = Rb;
    pa.gate = Gb;
    pa.sink = Sb;
    pa.out = Ob;
    pa.qn = p_qn16;
    pa.rn = p_rn;
    auto& ka = v.kv;
    ka.k = v.y[3];
    ka.v = v.y[4];
    ka.dk = v.global ? d_dyn : nullptr;
    ka.dv = v.global ? d_dyn + 32 : nullptr;
    ka.wk = pa.kw = DF(l.attn_k_conv);
    ka.wv = pa.vw = DF(l.attn_v_conv);
    ka.slot = d_tbl + slot;
    ka.conv_off_k = kConvOffK;
    ka.conv_off_v = kConvOffV;
    ka.pos = d_step + decode_rows;
    ka.scale = pa.conv_scale = 1.f / std::sqrt(v.global ? 9.f : 5.f);
    ka.qk_thr = pa.qk_thr = cfg->qk_clip;
    ka.eps = pa.eps = cfg->rms_eps;
    ka.ld = kSProj;
    ka.ldd = 64;
    auto& aa = v.attn;
    aa.slot = ka.slot;
    aa.pos = ka.pos;
    aa.q = v.y[0];
    aa.r = v.y[2];
    aa.gate = v.y[1];
    aa.qscale = pa.qscale = DF(l.attn_q_clip);
    aa.rclip = pa.rclip = DF(l.attn_rel_clip);
    aa.bt = pa.bt = f.bt;
    aa.sink = d_sink;
    aa.out = d_ob;
    aa.ws_o = d_ws_o;
    aa.ws_m = d_ws_m;
    aa.ws_l = d_ws_l;
    aa.swa = pa.swa = !v.global;
    aa.qk_thr = ka.qk_thr;
    aa.r_thr = pa.r_thr = cfg->rel_clip;
    aa.tau_floor = pa.tau_floor = float(cfg->log_scale_floor);
    aa.tau_alpha = pa.tau_alpha = cfg->log_scale_alpha;
    aa.ldp = kSProj;
    aa.ws_tok = static_cast<int>(kMaxSplit * 8 * 12);
    if (f.proj || f.bproj) {
      const auto& wt = visit ? l.attn_gate : l.attn_q;
      v.prefetch[ProjectionWeight].Add(D(wt), wt.size_bytes);
    }
    if (f.oproj || f.boproj) {
      v.prefetch[OutputWeight].Add(D(l.attn_output), l.attn_output.size_bytes);
      if (ctl_half)
        v.prefetch[OutputWeight].Add(HW(l.ffn_gate_inp),
                                     l.ffn_gate_inp.size_bytes / 2);
    }
    if (visit + 1 < cfg->n_visits) {
      const auto ip2 = cfg->PhysOfVisit(visit + 1);
      const auto& n = w->layers[ip2];
      v.prefetch[NextWeight].Add(D(n.attn_q), n.attn_q.size_bytes);
      if (ctl_half && cfg->VisitSlot(visit + 1, ip2) != ip2)
        for (int j = 0; j < 3; ++j) {
          const auto& c = n.loop[kStreamQ + j];
          v.prefetch[NextWeight].Add(HW(c.down), c.down.size_bytes / 2);
          v.prefetch[NextWeight].Add(HW4(c.gain), c.gain.size_bytes / 2);
          v.prefetch[NextWeight].Add(HW4(c.forget), c.forget.size_bytes / 2);
        }
    }
    return v;
  }
  struct DecodeFrame {
    using Op = core::plan::BoundLaunch;
    Impl& e;
    const DecodeProgram& p;
    int ctx, begin, n;
    int prelude_n{};
    bool partials{};
    fs::ConvResidArgs deferred{};
    bool pending{};
    const VisitOperands& V(const Op& op) const {
      return e.prefill->visits[op.shape.range];
    }
    const LayerWeights& L(const Op& op) const { return e.w->layers[op.layer]; }
    auto stream() const { return e.ds; }
    int ff() const { return static_cast<int>(e.cfg->n_ff_expert); }
    int experts() const { return static_cast<int>(e.cfg->n_expert); }
    int vocab() const { return static_cast<int>(e.cfg->n_vocab_text); }
    void Embed() {
      kk::EmbedRows(stream(), static_cast<int>(e.w->token_embd.type),
                    e.D(e.w->token_embd), kEmbd, e.d_step, e.nb, e.d_cur,
                    kEmbd);
    }
    void EmbedNorm() {
      kk::RmsNorm(stream(), e.d_cur, kEmbd, e.DF(e.w->token_embd_norm), e.d_cur,
                  kEmbd, kEmbd, e.nb, e.cfg->rms_eps);
    }
    void Flush() {
      fs::ConvResid(stream(), deferred, e.nb);
      pending = false;
    }
    void copy(float* dst, const float* src) {
      Check(hipMemcpyAsync(dst, src, std::size_t(e.nb) * kEmbd * sizeof(float),
                           hipMemcpyDeviceToDevice, stream()),
            "decode bank");
    }
    void SavePrelude() {
      copy(e.d_prelude, e.d_cur);
      prelude_n = e.d_ns;
    }
    void SaveBank() { copy(e.d_bankout, e.d_cur); }
    void RestorePrelude() { copy(e.d_cur, e.d_prelude); }
    void Messages() {
      fs::MixJob m{};
      for (int j = prelude_n + 1; j < e.d_ns; ++j)
        m.st[m.n++] = e.d_states[j];
      m.st[m.n++] = e.d_bankout;
      m.query = e.msgq_all;
      m.out = e.d_msgs;
      m.ntok = e.nb;
      m.nq = 4 * e.cfg->CoreLen();
      fs::Mix(stream(), m, e.cfg->rms_eps);
      e.d_ns = prelude_n;
    }
    bool issued_touch{};
    void Touch(const Op& op) {
      if (std::exchange(issued_touch, true))
        Fence(e.ds, e.dps, e.ev_pf);
      fs::TouchN(e.dps, V(op).prefetch[op.shape.cols], kPrefetchBlocks);
    }
    void mix(const float* query, float* out, int nq, const float* const* norm,
             int stride) {
      fs::MixJob m{};
      for (int j = 0; j < e.d_ns; ++j)
        m.st[m.n++] = e.d_states[j];
      m.st[m.n++] = e.d_cur;
      m.query = query;
      m.out = out;
      m.nq = nq;
      m.ntok = e.nb;
      m.ostride = stride;
      if (norm)
        for (int j = 0; j < nq; ++j)
          m.nw[j] = norm[j];
      if (pending) {
        m.has_cr = 1;
        m.cr = deferred;
        pending = false;
      }
      fs::Mix(stream(), m, e.cfg->rms_eps);
    }
    void MixAttention(const Op& op) {
      const auto& v = V(op);
      mix(e.DF(L(op).attn_res_query), v.loop ? e.d_mixed : e.d_in,
          v.global ? 3 : 1, v.loop ? nullptr : v.norm, kSIn);
    }
    void CaptureVisit(const Op& op) {
      e.CaptureFeature(stream(), e.d_cur, e.nb, DraftTap(V(op).slot), e.d_feat);
    }
    template<int Side>
    void control(const Op& op) {
      fs::CtlGate(stream(), V(op).controller[Side], e.cfg->rms_eps, e.nb);
    }
    template<int Side>
    void control_norm(const Op& op) {
      const auto& v = V(op);
      fs::CtlApplyRms(stream(), v.controller[Side], v.norms[Side], e.d_ccnt,
                      e.cfg->rms_eps, e.nb);
    }
    void AttentionNorm(const Op& op) {
      fs::Rms(stream(), V(op).norms[0], e.cfg->rms_eps, e.nb);
    }
    void QuantInputs(const Op& op) {
      fs::QuantRows(stream(), kEmbd, e.d_in, V(op).ni, kSIn, e.nb, e.d_qa,
                    e.d_qs);
    }
    bool ProjectMma(const Op& op) {
      const auto& v = V(op);
      return fs::ProjMma(stream(), v.q8, e.d_qa, e.d_qs, v.ni, e.d_proj, e.nb,
                         kSIn, kSProj, e.d_in);
    }

    void ProjectQ8(const Op& op) {
      const auto& v = V(op);
      DecodeTiles(e.nb, [&](auto off, int count) {
        auto pc = v.q8;
        for (int j = 0; j < pc.tn; ++j)
          pc.ty[j] += off * pc.tys[j];
        fs::ProjMulti(stream(), pc, e.d_in + off * kSIn, v.ni,
                      e.d_proj + off * kSProj, count, kSIn, kSProj);
      });
    }
    void ProjectBf16(const Op& op) {
      auto g = V(op).bf16;
      g.nb = e.nb;
      fs::GemvBf16(stream(), g);
    }
    void ProjectMatrix(const Op& op) {
      const auto j = op.shape.cols;
      const auto& v = V(op);
      const int rows = v.q8.m[j];
      e.lf[op.layer].dense[projection_order[j]].Run(stream(), v.x[j], kEmbd,
                                                    v.y[j], rows, 1);
    }
    void InputTerms(const Op& op) {
      const auto& v = V(op);
      e.Project(e.lf[op.layer].inputs, stream(), e.DPass(), kSIn, e.nb,
                {{v.x[0], v.y[0], kSProj},
                 {v.x[1], v.y[1], kSProj},
                 {v.x[3], v.y[3], kSProj},
                 {v.x[4], v.y[4], kSProj}});
    }
    void Tiny(const Op& op) { fs::Tiny(stream(), V(op).tiny, e.nb); }
    void TinyMatrix(const Op& op) {
      const auto j = op.shape.cols;
      const auto& t = V(op).tiny;
      e.lf[op.layer].dense[5 + j].Run(stream(), t.x[j], kEmbd, t.y[j],
                                      t.rows[j], 1);
    }
    fs::KvPrepArgs kv(const VisitOperands& v) const {
      auto a = v.kv;
      a.cap = e.VCap(v.slot);
      a.ri = e.VRows();
      return a;
    }
    fs::AttnArgs attention(const VisitOperands& v) const {
      auto a = v.attn;
      a.chunk = v.global ? std::max(std::clamp(ctx / 32, 128, 2048),
                                    (ctx / 256 + 63) / 64 * 64)
                         : 128;
      a.nsplit = v.global ? (ctx + a.chunk - 1) / a.chunk : 8;
      return a;
    }
    void PrepareKv(const Op& op) { fs::KvPrep(stream(), kv(V(op)), e.nb); }
    void FlushKv(const Op& op) {
      const auto& k = V(op).kv;
      fs::KvarnFlushRows(stream(), k.slot, k.pos, e.nb, e.eng->kvarn_,
                         e.kvarn_staging);
    }
    void KvAttention(const Op& op) {
      const auto& v = V(op);
      fs::KvAttnDecode(stream(), kv(v), attention(v), e.nb);
    }
    template<bool Kvarn, TileRange Range>
    void attend(const Op& op) {
      const auto aa = attention(V(op));
      DecodeTiles<Range>(e.nb, [&](auto off, int count) {
        auto a = aa;
        a.slot += off * e.cfg->n_visits;
        a.pos += off;
        a.q += off * kSProj;
        a.r += off * kSProj;
        a.gate += off * kSProj;
        a.sink += off * 24;
        a.out += off * kQ;
        if constexpr (Kvarn)
          fs::KvarnAttnDecode(stream(), a, e.eng->kvarn_, count);
        else if constexpr (Range == TileRange::kShared)
          fs::AttnDecodeRows(stream(), a, count);
        else
          fs::AttnDecode(stream(), a, count);
      });
    }
    void QuantOutput() {
      fs::QuantRows(stream(), kQ, e.d_ob, 1, kQ, e.nb, e.d_qa, e.d_qs);
    }
    void OutputMma(const Op& op) {
      fs::GemvMma(stream(), kQ, e.D(L(op).attn_output), e.d_qa, e.d_qs, e.d_ao,
                  kEmbd, 0.f, e.nb);
    }
    void OutputQ8(const Op& op) {
      DecodeTiles(e.nb, [&](auto off, int count) {
        fs::GemvQ8(stream(), kQ, e.D(L(op).attn_output), e.d_ob + off * kQ,
                   e.d_ao + off * kEmbd, kEmbd, 0.f, count);
      });
    }
    void OutputMatrix(const Op& op) {
      e.lf[op.layer].dense[8].Run(stream(), e.d_ob, kQ, e.d_ao, kEmbd, e.nb);
    }
    void OutputTerms(const Op& op) {
      e.Project(e.lf[op.layer].output, stream(), e.DPass(), kQ, e.nb,
                {{e.d_ob, e.d_ao, kEmbd}});
    }
    void residual(const Op& op, bool ffn) {
      const auto& l = L(op);
      const auto& v = V(op);
      deferred = {};
      deferred.x = ffn ? (partials ? e.d_moe_part : e.d_moe) : e.d_ao;
      deferred.nsum = ffn && partials ? 8 : 0;
      deferred.w = e.DF(ffn ? l.ffn_post_conv : l.attn_post_conv);
      deferred.slot = v.kv.slot;
      deferred.conv_off = ffn ? kConvOffFfn : kConvOffAttn;
      deferred.scale = 1.f / std::sqrt(5.f);
      deferred.cur = e.d_cur;
      deferred.cap = e.VCap(v.slot);
      deferred.ri = e.VRows();
      if (!ffn && op.layer % e.cfg->attn_res_block == 0) {
        if (e.nblk_alloc >= int(std::size(e.d_blk)))
          throw std::runtime_error("inkling2: too many blocks");
        deferred.blk = e.d_blk[e.nblk_alloc++];
        e.d_states[e.d_ns++] = deferred.blk;
      }
      pending = true;
    }
    void MixFfn(const Op& op) {
      residual(op, false);
      const bool loop = V(op).loop;
      const float* norm = e.DF(L(op).ffn_norm);
      mix(e.DF(L(op).ffn_res_query), loop ? e.d_mixf : e.d_h, 1,
          loop ? nullptr : &norm, 0);
    }
    void Router(const Op& op) {
      const auto& l = L(op);
      partials = e.lf[op.layer].moe >= 0;
      fs::Router(stream(), e.HW(l.ffn_gate_inp), e.DF(l.exp_probs_b), e.d_h,
                 e.d_rlog, e.d_counter, e.d_ids8, e.d_wts8,
                 e.cfg->expert_weights_scale, e.nb, e.ctl_half);
    }
    void SaveResidual(const Op& op) { residual(op, true); }
    const float* x() const { return e.d_h + std::size_t(begin) * kEmbd; }
    const int* ids() const { return e.d_ids8 + std::size_t(begin) * 8; }
    const float* weights() const { return e.d_wts8 + std::size_t(begin) * 8; }
    float* result() const { return e.d_moe + std::size_t(begin) * kEmbd; }
    float* partial() const {
      return e.d_moe_part + std::size_t(begin) * 8 * kEmbd;
    }
    const float* scale(const TensorRef& wt) const {
      return wt ? e.DF(wt) : nullptr;
    }
    int slots() const { return std::min(experts(), 8 * n); }
    void RouteGroup() { fs::MoeRouteGroup(stream(), ids(), 8 * n, e.d_groups); }
    void RouteBuild() {
      fs::RouteBuild(stream(), ids(), 8 * n, experts(), e.off_d, e.sorted_d);
    }
    template<bool Down>
    void quant_expert(const Op& op) {
      fs::MoeQuantGrouped(stream(), e.lf[op.layer].moe, Down ? e.d_act8 : x(),
                          Down ? 8 * n : n, Down ? ff() : kEmbd, e.d_groups);
    }
    void GroupedGate(const Op& op) {
      const auto& l = L(op);
      fs::MoeGuGrouped(stream(), e.lf[op.layer].moe, e.D(l.ffn_gate_up_exps),
                       scale(l.ffn_gate_up_scale), e.d_groups, slots(),
                       e.d_act8, ff(), e.cfg->situ_beta,
                       e.cfg->situ_linear_beta);
    }
    void GroupedDown(const Op& op) {
      const auto& l = L(op);
      fs::MoeDownGrouped(stream(), e.lf[op.layer].moe, e.D(l.ffn_down_exps),
                         scale(l.ffn_down_scale), e.d_groups, slots(),
                         weights(), partial(), kEmbd);
    }
    bool FusedExperts(const Op& op) {
      const auto& l = L(op);
      return fs::MoeGuDown(stream(), e.lf[op.layer].moe,
                           e.D(l.ffn_gate_up_exps), scale(l.ffn_gate_up_scale),
                           e.D(l.ffn_down_exps), scale(l.ffn_down_scale), x(),
                           ids(), weights(), e.d_act8, partial(), e.d_moe_cnt,
                           ff(), kEmbd, e.cfg->situ_beta,
                           e.cfg->situ_linear_beta, n);
    }
    void ExpertGate(const Op& op) {
      const auto& l = L(op);
      fs::MoeGu(stream(), e.lf[op.layer].moe, e.D(l.ffn_gate_up_exps),
                scale(l.ffn_gate_up_scale), x(), ids(), e.d_act8, ff(),
                e.cfg->situ_beta, e.cfg->situ_linear_beta, n);
    }
    void ExpertDown(const Op& op) {
      const auto& l = L(op);
      fs::MoeDownE(stream(), e.lf[op.layer].moe, e.D(l.ffn_down_exps),
                   scale(l.ffn_down_scale), e.d_act8, ids(), weights(),
                   partial(), kEmbd, n);
    }
    template<bool Down, bool Bf16>
    void expert_matrix(const Op& op) {
      e.ExpertMatrix<Down, Bf16>(L(op), e.lf[op.layer], stream(),
                                 Down ? e.act : x(), Down ? e.ye : e.gu, n,
                                 e.d_groups, e.sorted_d, e.off_d);
    }
    void ExpertSitu() {
      kk::Situ(stream(), e.gu, e.act, ff(), 8 * n, e.cfg->situ_beta,
               e.cfg->situ_linear_beta);
    }
    void CombineExperts() {
      kk::MoeCombine(stream(), e.ye, weights(), result(), kEmbd, n, 8);
    }
    void ExpertRuns(const Op& op) {
      auto split = [&](const Session& ss) {
        return !ss.term_layout_.empty() && ss.term_layout_[op.layer].experts;
      };
      partials =
          partials &&
          (e.decode_sessions.empty() ||
           std::ranges::any_of(e.decode_sessions,
                               [&](const Session* ss) { return !split(*ss); }));
      e.VisitRows(split, [&](int start, int count, bool adapted) {
        begin = start;
        n = count;
        run(adapted ? p.adapted_experts[op.layer] : p.experts[op.layer]);
      });
      begin = 0;
      n = e.nb;
    }
    void AdaptedExperts(const Op& op) {
      e.ExpertProjections(stream(), L(op), e.lf[op.layer], x(), ids(),
                          weights(), n, result(), e.DPass(), begin);
    }
    void ZeroPartials() {
      if (partials)
        Check(hipMemsetAsync(partial(), 0,
                             std::size_t(n) * 8 * kEmbd * sizeof(float),
                             stream()),
              "expert partials");
    }
    void CopyPartials() {
      if (partials)
        Check(hipMemcpy2DAsync(partial(), 8 * kEmbd * sizeof(float), result(),
                               kEmbd * sizeof(float), kEmbd * sizeof(float), n,
                               hipMemcpyDeviceToDevice, stream()),
              "expert partials");
    }
    void OutputMix() {
      mix(e.DF(e.w->output_res_query), e.d_mixf, 1, nullptr, 0);
    }
    void OutputNorm() {
      kk::RmsNorm(stream(), e.d_mixf, kEmbd, e.DF(e.w->output_norm), e.d_hn,
                  kEmbd, kEmbd, e.nb, e.cfg->rms_eps);
    }
    void CaptureOutput() {
      e.CaptureFeature(stream(), e.d_hn, e.nb, 3, e.d_feat);
    }
    const float* hx() const { return e.d_hn + std::size_t(begin) * kEmbd; }
    float* hy() const { return e.logits_d + std::size_t(begin) * vocab(); }
    void QuantHead() {
      fs::QuantRows(stream(), kEmbd, hx(), 1, kEmbd, n, e.d_qa, e.d_qs);
    }
    void HeadMma() {
      fs::GemvMma(stream(), kEmbd, e.D(e.w->output), e.d_qa, e.d_qs, hy(),
                  vocab(), e.cfg->logit_softcap, n);
    }
    void HeadQ8() {
      DecodeTiles(n, [&](auto off, int count) {
        fs::GemvQ8(stream(), kEmbd, e.D(e.w->output), hx() + off * kEmbd,
                   hy() + off * vocab(), vocab(), e.cfg->logit_softcap, count);
      });
    }
    void HeadBf16() {
      fs::Bf16Gemv g{};
      g.k = kEmbd;
      g.x = hx();
      g.ldx = kEmbd;
      g.nb = n;
      g.softcap = e.cfg->logit_softcap;
      g.m[g.n++] = {.w = e.D(e.w->output),
                    .rows = vocab(),
                    .in = 0,
                    .y = hy(),
                    .ys = vocab()};
      fs::GemvBf16(stream(), g);
    }
    void HeadGemm() {
      e.head_matrix.Run(stream(), hx(), kEmbd, hy(), vocab(), n, vocab());
    }
    void HeadSoftcap() {
      kk::Softcap(stream(), hy(), std::int64_t(n) * vocab(),
                  e.cfg->logit_softcap);
    }
    void HeadTerms() {
      e.Project(e.head_terms, stream(), e.DPass(), kEmbd, n,
                {{hx(), hy(), vocab(), vocab()}}, {}, begin);
    }
    void HeadRuns() {
      e.VisitRows([](const Session& ss) { return ss.head_term_; },
                  [&](int start, int count, bool split) {
                    begin = start;
                    n = count;
                    run(split ? p.adapted_head : p.head);
                  });
    }
    void run(std::span<const core::plan::BoundLaunch> list) {
      if (!core::plan::ExecutePlan(list, this))
        throw std::runtime_error(
            "inkling2: decode family rejected its prepared geometry");
    }
  };
  void PrepareDecodePlans() {
    using namespace core::plan;
    using F = DecodeFrame;
    const KernelTable kernels{
        {"AdaptedExperts", FamilyKernel<F, &F::AdaptedExperts>},
        {"AttentionNorm", FamilyKernel<F, &F::AttentionNorm>},
        {"Bf16ExpertDown", FamilyKernel<F, &F::expert_matrix<true, true>>},
        {"Bf16ExpertGate", FamilyKernel<F, &F::expert_matrix<false, true>>},
        {"CaptureOutput", FamilyKernel<F, &F::CaptureOutput>},
        {"CaptureVisit", FamilyKernel<F, &F::CaptureVisit>},
        {"CombineExperts", FamilyKernel<F, &F::CombineExperts>},
        {"ControllerAttention", FamilyKernel<F, &F::control<0>>},
        {"ControllerAttentionNorm", FamilyKernel<F, &F::control_norm<0>>},
        {"ControllerFfn", FamilyKernel<F, &F::control<1>>},
        {"ControllerFfnNorm", FamilyKernel<F, &F::control_norm<1>>},
        {"CopyPartials", FamilyKernel<F, &F::CopyPartials>},
        {"Embed", FamilyKernel<F, &F::Embed>},
        {"EmbedNorm", FamilyKernel<F, &F::EmbedNorm>},
        {"ExpertDown", FamilyKernel<F, &F::ExpertDown>},
        {"ExpertGate", FamilyKernel<F, &F::ExpertGate>},
        {"ExpertRuns", FamilyKernel<F, &F::ExpertRuns>},
        {"ExpertSitu", FamilyKernel<F, &F::ExpertSitu>},
        {"Flush", FamilyKernel<F, &F::Flush>},
        {"FlushKv", FamilyKernel<F, &F::FlushKv>},
        {"FusedExperts", FamilyKernel<F, &F::FusedExperts>},
        {"GenericExpertDown", FamilyKernel<F, &F::expert_matrix<true, false>>},
        {"GenericExpertGate", FamilyKernel<F, &F::expert_matrix<false, false>>},
        {"GroupedDown", FamilyKernel<F, &F::GroupedDown>},
        {"GroupedGate", FamilyKernel<F, &F::GroupedGate>},
        {"HeadBf16", FamilyKernel<F, &F::HeadBf16>},
        {"HeadGemm", FamilyKernel<F, &F::HeadGemm>},
        {"HeadMma", FamilyKernel<F, &F::HeadMma>},
        {"HeadQ8", FamilyKernel<F, &F::HeadQ8>},
        {"HeadRuns", FamilyKernel<F, &F::HeadRuns>},
        {"HeadSoftcap", FamilyKernel<F, &F::HeadSoftcap>},
        {"HeadTerms", FamilyKernel<F, &F::HeadTerms>},
        {"InputTerms", FamilyKernel<F, &F::InputTerms>},
        {"KvAttention", FamilyKernel<F, &F::KvAttention>},
        {"KvarnAttention", FamilyKernel<F, &F::attend<true, TileRange::kAll>>},
        {"Messages", FamilyKernel<F, &F::Messages>},
        {"MixAttention", FamilyKernel<F, &F::MixAttention>},
        {"MixFfn", FamilyKernel<F, &F::MixFfn>},
        {"OutputBf16", FamilyKernel<F, &F::OutputMatrix>},
        {"OutputMatrix", FamilyKernel<F, &F::OutputMatrix>},
        {"OutputMix", FamilyKernel<F, &F::OutputMix>},
        {"OutputMma", FamilyKernel<F, &F::OutputMma>},
        {"OutputNorm", FamilyKernel<F, &F::OutputNorm>},
        {"OutputQ8", FamilyKernel<F, &F::OutputQ8>},
        {"OutputTerms", FamilyKernel<F, &F::OutputTerms>},
        {"PrepareKv", FamilyKernel<F, &F::PrepareKv>},
        {"ProjectBf16", FamilyKernel<F, &F::ProjectBf16>},
        {"ProjectMatrix", FamilyKernel<F, &F::ProjectMatrix>},
        {"ProjectMma", FamilyKernel<F, &F::ProjectMma>},
        {"ProjectQ8", FamilyKernel<F, &F::ProjectQ8>},
        {"QuantExpertActivation", FamilyKernel<F, &F::quant_expert<true>>},
        {"QuantExpertInput", FamilyKernel<F, &F::quant_expert<false>>},
        {"QuantHead", FamilyKernel<F, &F::QuantHead>},
        {"QuantInputs", FamilyKernel<F, &F::QuantInputs>},
        {"QuantOutput", FamilyKernel<F, &F::QuantOutput>},
        {"RestorePrelude", FamilyKernel<F, &F::RestorePrelude>},
        {"RouteBuild", FamilyKernel<F, &F::RouteBuild>},
        {"RouteGroup", FamilyKernel<F, &F::RouteGroup>},
        {"Router", FamilyKernel<F, &F::Router>},
        {"SaveBank", FamilyKernel<F, &F::SaveBank>},
        {"SavePrelude", FamilyKernel<F, &F::SavePrelude>},
        {"SaveResidual", FamilyKernel<F, &F::SaveResidual>},
        {"Tiny", FamilyKernel<F, &F::Tiny>},
        {"TinyMatrix", FamilyKernel<F, &F::TinyMatrix>},
        {"TouchNext", FamilyKernel<F, &F::Touch>},
        {"TouchOutput", FamilyKernel<F, &F::Touch>},
        {"TouchProjection", FamilyKernel<F, &F::Touch>},
        {"VerifyAttention",
         FamilyKernel<F, &F::attend<false, TileRange::kAll>>},
        {"VerifyAttentionRows",
         FamilyKernel<F, &F::attend<false, TileRange::kShared>>},
        {"VerifyAttentionTail",
         FamilyKernel<F, &F::attend<false, TileRange::kTail>>},
        {"ZeroPartials", FamilyKernel<F, &F::ZeroPartials>},
    };
    const auto format = PlanOf(*w);
    const auto mask = DecodeShape::Mask(*cfg, format, IsKvarn(eng->kv_));
    std::vector<DecodeSites> sites;
    for (unsigned i = 0; i < cfg->n_phys; ++i)
      sites.push_back({bool(w->layers[i].attn_res_query), !lf[i].inputs.empty(),
                       !lf[i].output.empty(), lf[i].expert_terms()});
    decltype(decode_plans) plans;
    for (int width = 1; width <= std::min(decode_rows, int(kDecodeTile) + 1);
         ++width)
      for (int pass = 0; pass < 3; ++pass)
        for (int pf = 0; pf < 3; ++pf) {
          const auto key = DecodeShape::Of(width, pass != 0, pass == 1, pf != 0,
                                           pf == 2 ? 8192 : 2048, mask);
          auto [it, added] = plans.try_emplace(key);
          if (!added)
            continue;
          auto& program = it->second;
          program.launches = BuildPlan(
              DecodeLaunchList(*cfg, format, sites, key, IsKvarn(eng->kv_),
                               bool(dsp), !head_terms.empty()),
              kernels);
          auto bind = [&](unsigned layer, auto emit) {
            LaunchList list;
            emit([&](std::string_view name) {
              list.launches.push_back({name, Shape::PassRows(), {}, {}, layer});
            });
            return BuildPlan(std::move(list), kernels);
          };
          program.experts.resize(sites.size());
          program.adapted_experts.resize(sites.size());
          for (unsigned i = 0; i < sites.size(); ++i)
            if (sites[i].experts) {
              program.experts[i] = bind(i, [&](auto add) {
                DecodeExperts(format.layer[i], key,
                              [&](auto name, auto&&, auto&&) { add(name); });
              });
              program.adapted_experts[i] = bind(i, [&](auto add) {
                add("AdaptedExperts");
                if (format.layer[i].moe >= 0) {
                  add("ZeroPartials");
                  add("CopyPartials");
                }
              });
            }
          if (!head_terms.empty()) {
            program.head = bind(cfg->n_phys, [&](auto add) {
              DecodeHead(format, key,
                         [&](auto name, auto&&, auto&&) { add(name); });
            });
            program.adapted_head = bind(cfg->n_phys, [&](auto add) {
              add("HeadGemm");
              add("HeadTerms");
              add("HeadSoftcap");
            });
          }
        }
    decode_plans.swap(plans);
    decode_mask = mask;
  }
  // Graph capture and eager decode enqueue exactly the same bound launches.
  void RunDecodePlan(int bucket_ctx) {
    const auto& p = decode_plans.at(
        DecodeShape::Of(nb, verify_mode, verify_one_session, decode_prefetch,
                        bucket_ctx, decode_mask));
    DecodeFrame frame{*this, p, bucket_ctx, 0, nb};
    nblk_alloc = 0;
    d_ns = 0;
    if (!core::plan::ExecutePlan(
            p.launches, &frame, [&] { return Fence(ds, dps, ev_pf); },
            [&] { return Fence(dps, ds, ev_pfj); }))
      throw std::runtime_error(
          "inkling2: decode family rejected its prepared geometry");
  }

  static int BucketCtx(int pos) {
    int c = 2048;
    while (c < pos + 1)
      c *= 2;
    return c;
  }

  /// Captures the decode step of the current `nb` and `ctx` into a graph.
  /// Returns graphs.end() when the capture was invalidated: the cache adapter
  /// issues hipMemcpy on the legacy stream from other threads without the
  /// engine mutex, and the runtime can refuse such a copy while a capture is
  /// open even in thread-local mode.
  std::map<GraphKey, hipGraphExec_t>::iterator CaptureGraph(int ctx,
                                                            GraphKey key) {
    auto& map = verify_mode ? vgraphs : graphs;
    // Exclusive: no cache or vision thread may issue a device call while the
    // capture is open.
    const std::unique_lock<std::shared_mutex> gate(CaptureGate());
    if (hipStreamBeginCapture(ds, hipStreamCaptureModeThreadLocal) !=
        hipSuccess) {
      (void)hipGetLastError();
      if (failed_graphs.insert(key).second)
        std::fprintf(
            stderr,
            "inkling2: decode graph capture could not start for context bucket "
            "%d, width %d; those steps run without a graph\n",
            ctx, key.rows);
      return map.end();
    }
    bool ok = true;
    try {
      RunDecodePlan(ctx);
    } catch (const std::exception&) {
      ok = false;
    }
    hipGraph_t g = nullptr;
    if (hipStreamEndCapture(ds, &g) != hipSuccess || g == nullptr)
      ok = false;
    hipGraphExec_t ex = nullptr;
    if (ok && hipGraphInstantiateWithFlags(&ex, g, 0) != hipSuccess)
      ok = false;
    if (g)
      (void)hipGraphDestroy(g);
    (void)hipGetLastError();
    if (!ok) {
      if (failed_graphs.insert(key).second)
        std::fprintf(stderr,
                     "inkling2: decode graph capture failed for context bucket "
                     "%d, width %d; those steps run without a graph\n",
                     ctx, key.rows);
      return map.end();
    }
    return map.emplace(key, ex).first;
  }

  /// All 48 visits can run through the batched fast kernels (needed for nb >
  /// 1).
  [[nodiscard]] bool BatchCapable() const { return batch_ok; }

  void Decode(Session& ss, std::int32_t token, std::vector<float>* out) {
    Session* sp = &ss;
    std::vector<float>* op = out;
    DecodeN(&sp, &token, &op, 1);
  }

  void LaunchLinearSample(std::span<const Engine::LinearSample> linear, int n) {
    if (linear.empty())
      return;
    for (int r = 0; r < n; ++r) {
      h_ls_temp[r] = linear[r].temperature;
      h_ls_minp[r] = linear[r].min_p;
      h_ls_u[r] = linear[r].u;
    }
    Check(hipMemcpyAsync(d_ls_temp, h_ls_temp,
                         static_cast<std::size_t>(n) * sizeof(float),
                         hipMemcpyHostToDevice, ds),
          "ls temp");
    Check(hipMemcpyAsync(d_ls_minp, h_ls_minp,
                         static_cast<std::size_t>(n) * sizeof(float),
                         hipMemcpyHostToDevice, ds),
          "ls minp");
    Check(hipMemcpyAsync(d_ls_u, h_ls_u,
                         static_cast<std::size_t>(n) * sizeof(double),
                         hipMemcpyHostToDevice, ds),
          "ls u");
    fs::LinearSampleArgs la{};
    la.logits = logits_d;
    la.rows = n;
    la.vocab = static_cast<int>(cfg->n_vocab_text);
    la.temp = d_ls_temp;
    la.min_p = d_ls_minp;
    la.u = d_ls_u;
    la.ws = d_ls_ws;
    la.out = d_ls_out;
    fs::RowsLinearSample(ds, la);
    Check(hipMemcpyAsync(h_ls_out, d_ls_out,
                         static_cast<std::size_t>(n) * sizeof(int),
                         hipMemcpyDeviceToHost, ds),
          "ls out");
  }

  /// Counts give the verified rows per session (one each at decode).
  /// Adapted batches run eagerly; plain batches reuse their captured graph.
  struct LoraStep {
    Impl& impl;
    LoraStep(Impl& i, Session* const* sess, const int* counts, int ng)
        : impl(i) {
      if (!impl.lora)
        return;
      bool any = false;
      std::uint32_t end = 0;
      for (int g = 0; g < ng; ++g)
        any = any || sess[g]->lora_words_ != nullptr;
      if (!any)
        return;
      if (ng > static_cast<int>(impl.dpass.size()))
        throw std::runtime_error(
            "inkling2: LoRA step exceeds loaded session storage");
      for (int g = 0; g < ng; ++g) {
        end += counts != nullptr ? static_cast<std::uint32_t>(counts[g]) : 1U;
        impl.dpass[static_cast<std::size_t>(g)] = SessionSpan(end, sess[g]);
      }
      impl.decode_sessions = {sess, static_cast<std::size_t>(ng)};
    }
    ~LoraStep() { impl.decode_sessions = {}; }
    LoraStep(const LoraStep&) = delete;
    LoraStep& operator=(const LoraStep&) = delete;
  };

  int DispatchRows(Session* const* sessions, const int* tokens,
                   const int* counts, int groups) {
    const bool verifying = counts != nullptr;
    int n = 0, maxpos = 0;
    Check(hipStreamSynchronize(s), "pre-step sync");
    for (int g = 0; g < groups; ++g) {
      const int pos = static_cast<int>(sessions[g]->pos_),
                count = verifying ? counts[g] : 1;
      if (verifying && BucketCtx(pos + count - 1) != BucketCtx(pos))
        throw std::runtime_error("inkling2: verification crosses a bucket");
      maxpos = std::max(maxpos, pos + count - 1);
      for (int j = 0; j < count; ++j, ++n) {
        step_rows[n] = tokens[n];
        step_rows[decode_rows + n] = pos + j;
        if (verifying)
          step_rows[2 * decode_rows + n] = j;
        Check(hipMemcpyAsync(d_tbl + n * 48, sessions[g]->tbl_,
                             48 * sizeof(fs::SlotEntry),
                             hipMemcpyDeviceToDevice, ds),
              "slot table");
      }
    }
    nb = n;
    Check(hipMemcpyAsync(d_step, step_rows.data(),
                         ((1 + int(verifying)) * decode_rows + n) * sizeof(int),
                         hipMemcpyHostToDevice, ds),
          "step");
    verify_mode = verifying;
    verify_one_session = groups == 1;
    struct Reset {
      Impl& e;
      ~Reset() {
        e.verify_mode = false;
        e.verify_one_session = true;
      }
    } reset{*this};
    const LoraStep rows(*this, sessions, counts, groups);
    const auto ctx = BucketCtx(maxpos);
    const GraphKey key{ctx, n, verifying, verifying && groups > 1,
                       decode_prefetch};
    auto& cache = verifying ? vgraphs : graphs;
    auto it = cache.end();
    if (decode_sessions.empty()) {
      it = cache.find(key);
      if (it == cache.end() && !failed_graphs.contains(key))
        it = CaptureGraph(ctx, key);
    }
    if (it == cache.end())
      RunDecodePlan(ctx);
    else
      Check(hipGraphLaunch(it->second, ds), "graph launch");
    return n;
  }
  struct RowOutput {
    Impl& e;
    Session* const* sessions;
    int n;
    const int* keep{};
    const int* first{};
    std::span<const Engine::LinearSample> linear{};
    void argmax() {
      fs::RowsArgmax(e.ds, e.logits_d, n, static_cast<int>(e.cfg->n_vocab_text),
                     e.d_amax_ws, e.d_amax);
      Check(hipMemcpyAsync(e.h_amax, e.d_amax, n * sizeof(int),
                           hipMemcpyDeviceToHost, e.ds),
            "argmax copy");
    }
    void draw() { e.LaunchLinearSample(linear, n); }
    void commit() {
      for (int g = 0; g < n; ++g)
        fs::CommitVerifyConv(
            e.ds, static_cast<const fs::SlotEntry*>(sessions[g]->tbl_),
            e.d_vcap, keep[g], first[g]);
    }
    void inject() {
      auto rows = std::span(e.draft_rows).first(n);
      for (int g = 0; g < n; ++g)
        rows[g] = {&sessions[g]->draft_,
                   e.d_feat + static_cast<std::size_t>(first ? first[g] : g) *
                                  Drafter::kFeatureFloats,
                   sessions[g]->pos_, keep ? keep[g] : 1};
      e.dsp->InjectRows(e.ds, rows);
    }
  };
  std::vector<Drafter::Rows> draft_rows;
  std::array<std::vector<core::plan::BoundLaunch>, 16> row_outputs;
  void BindRowOutputs() {
    using namespace core::plan;
    using F = RowOutput;
    const KernelTable kernels{{"Argmax", FamilyKernel<F, &F::argmax>},
                              {"Sample", FamilyKernel<F, &F::draw>},
                              {"CommitHistory", FamilyKernel<F, &F::commit>},
                              {"DraftInject", FamilyKernel<F, &F::inject>}};
    for (unsigned key = 0; key < row_outputs.size(); ++key)
      row_outputs[key] = BuildPlan(RowOutputList(key), kernels);
    draft_rows.resize(decode_rows);
  }
  void FinishRows(RowOutput frame, int* best, int* sampled, bool inject) {
    const unsigned key = (best ? ArgmaxRows : 0U) |
                         (sampled && !frame.linear.empty() ? SampleRows : 0U) |
                         (frame.keep ? CommitHistory : 0U) |
                         (inject && dsp ? InjectDraft : 0U);
    core::plan::ExecutePlan(row_outputs[key], &frame);
    Check(hipStreamSynchronize(ds), "row sync");
    if (best)
      std::memcpy(best, h_amax, frame.n * sizeof(int));
    if (key & SampleRows)
      std::memcpy(sampled, h_ls_out, frame.n * sizeof(int));
    nb = 1;
  }

  void DecodeN(Session* const* sess, const std::int32_t* tokens,
               std::vector<float>* const* outs, int n,
               std::int32_t* step_argmax = nullptr,
               const bool* pinned = nullptr,
               std::span<const Engine::LinearSample> linear = {},
               std::int32_t* step_sampled = nullptr) {
    DispatchRows(sess, tokens, nullptr, n);
    const std::size_t V = cfg->n_vocab_text;
    for (int b = 0; b < n; ++b) {
      if (outs[b] == nullptr) {  // device logits (Engine::Step)
        Check(hipMemcpyAsync(sess[b]->dlogits_, logits_d + b * V, V * 4,
                             hipMemcpyDeviceToDevice, ds),
              "logits copy");
        sess[b]->logits_stale_ = true;
        if (pinned != nullptr && pinned[b])
          Check(hipMemcpyAsync(h_rows + b * V, logits_d + b * V, V * 4,
                               hipMemcpyDeviceToHost, ds),
                "logits copy");
        continue;
      }
      outs[b]->resize(V);
      Check(hipMemcpyAsync(outs[b]->data(), logits_d + b * V, V * 4,
                           hipMemcpyDeviceToHost, ds),
            "logits copy");
      sess[b]->logits_stale_ = false;
    }
    FinishRows({*this, sess, n, nullptr, nullptr, linear}, step_argmax,
               step_sampled, true);
    for (int b = 0; b < n; ++b)
      sess[b]->pos_ += 1;
  }

  /// One verification step: for each of `ng` distinct sessions, counts[g]
  /// tokens at its next positions (rows of a session consecutive, sessions in
  /// order; at most decode_rows rows in all), every row with the arithmetic of
  /// a one-token decode at its position (the caller keeps each session's rows
  /// inside one attention bucket). No session advances; CommitVerify keeps a
  /// prefix of a session's rows.
  void VerifyN(Session* const* sess, const int* counts, int ng,
               const std::int32_t* tokens, std::span<const float>* out,
               std::int32_t* argmax,
               std::span<const Engine::LinearSample> linear = {},
               std::int32_t* sampled = nullptr) {
    const auto n = DispatchRows(sess, tokens, counts, ng);
    const std::size_t V = cfg->n_vocab_text;
    if (out != nullptr) {
      Check(
          hipMemcpyAsync(h_rows, logits_d, static_cast<std::size_t>(n) * V * 4,
                         hipMemcpyDeviceToHost, ds),
          "logits copy");
      *out = {h_rows, static_cast<std::size_t>(n) * V};
    }
    FinishRows({*this, sess, n, nullptr, nullptr, linear}, argmax, sampled,
               false);
  }

  /// Keeps the first `keep` rows of the session's verification rows, which
  /// start at step row `row0`.
  /// Keeps the first keep[g] rows of session g's verification rows, which
  /// start at step row row0[g].
  void CommitVerify(Session* const* ss, const int* keep, const int* row0,
                    int ng) {
    FinishRows({*this, ss, ng, keep, row0}, nullptr, nullptr, true);
    for (int g = 0; g < ng; ++g)
      ss[g]->pos_ += static_cast<std::size_t>(keep[g]);
  }

  void Tap(int visit, const char* what) {
    if (!eng->tap_)
      return;
    std::vector<float> row(kEmbd);
    Check(hipStreamSynchronize(s), "tap sync");
    Check(hipMemcpy(row.data(), cur, kEmbd * 4, hipMemcpyDeviceToHost),
          "tap copy");
    eng->tap_(visit, what, row);
  }

  using BoundList = std::vector<core::plan::BoundLaunch>;
  struct VisitProgram {
    BoundList ops;
    std::size_t expert_start;
  };
  using PrefillCache = core::plan::PlanCache<unsigned, VisitProgram>;
  struct PrefillPrograms {
    std::vector<std::unique_ptr<PrefillCache>> layers;
    std::array<BoundList, 2> trunk;
    BoundList head_input, head_output;
    std::vector<VisitOperands> visits;
    std::shared_ptr<Drafter> drafter;
  };
  std::shared_ptr<const PrefillPrograms> prefill;
  struct PrefillInputs {
    std::shared_ptr<void> words;
    std::shared_ptr<float> features;
    std::array<Session::TermLayout, Inkling2Config::kPhysLayers> layout{};
    LoraSpan table() const {
      return {~0U, static_cast<const LoraWord*>(words.get())};
    }
  };
  void PrefillMessage(unsigned ip, int bank_size, bool inverse) {
    const auto b = (ip - cfg->core_start) & 1;
    kk::MixStates st{};
    for (int i = 0; i < bank_size; ++i)
      st.ptr[st.n++] = bank[i];
    st.ptr[st.n++] = bankout;
    kk::Mix(ps, st, msgq[ip], 4, kEmbd, T, b ? msgs_next : msgs, cfg->rms_eps,
            inverse ? minv[b] : nullptr);
  }
  struct PrefillPass {
    Impl& e;
    Session& ss;
    const PrefillPrograms& programs;
    const PrefillInputs& inputs;
    int first;
    int prelude_count{}, bank_size{};
    std::optional<PrefillLayer> frame;
    std::span<const core::plan::BoundLaunch> tail;
    bool fork() { return Fence(e.s, e.ps, e.ev_fork); }
    bool join() { return Fence(e.ps, e.s, e.ev_join); }

    void embed() {
      kk::EmbedRows(e.s, static_cast<int>(e.w->token_embd.type),
                    e.D(e.w->token_embd), kEmbd, e.tok_d, e.T, e.cur, kEmbd);
    }
    void norm() {
      kk::RmsNorm(e.s, e.cur, kEmbd, e.DF(e.w->token_embd_norm), e.cur, kEmbd,
                  kEmbd, e.T, e.cfg->rms_eps);
    }
    void images() {
      for (const InputRows& r : e.input_rows) {
        const auto lo = std::max<std::size_t>(r.first, first);
        const auto hi = std::min<std::size_t>(r.first + r.count, first + e.T);
        if (lo < hi)
          Check(hipMemcpyAsync(e.cur + (lo - first) * kEmbd,
                               r.device + (lo - r.first) * kEmbd,
                               (hi - lo) * kEmbd * sizeof(float),
                               hipMemcpyDeviceToDevice, e.s),
                "input rows copy");
      }
    }
    void items() { e.UploadDenseItems(); }
    void save() {
      kk::Copy(e.s, e.cur, e.prelude, e.T * kEmbd);
      prelude_count = e.nblocks;
    }
    void restore() {
      bank_size = 0;
      for (int i = prelude_count + 1; i < e.nblocks; ++i)
        std::swap(e.blocks[i], e.bank[bank_size++]);
      std::swap(e.cur, e.bankout);
      kk::Copy(e.s, e.prelude, e.cur, e.T * kEmbd);
      e.nblocks = prelude_count;
    }
    void message(const core::plan::BoundLaunch& op) {
      e.PrefillMessage(e.cfg->PhysOfVisit(op.layer), bank_size,
                       op.writes.size() == 2);
    }
    void capture(const core::plan::BoundLaunch& op) {
      const auto ip = e.cfg->PhysOfVisit(op.layer);
      e.CaptureFeature(e.s, e.cur, e.T,
                       DraftTap(e.cfg->VisitSlot(op.layer, ip)),
                       inputs.features.get());
    }
    void layer(const core::plan::BoundLaunch& op) {
      const auto v = op.layer, ip = e.cfg->PhysOfVisit(v),
                 idx = e.cfg->VisitSlot(v, ip);
      const float* msg = nullptr;
      if (idx != ip) {
        const auto b = (ip - e.cfg->core_start) & 1;
        e.msg_inv = e.T >= kMsgInvTokens ? e.minv[b] : nullptr;
        msg = b ? e.msgs_next : e.msgs;
      }
      const auto terms = inputs.layout[ip];
      const unsigned key = (e.T >= kFusedCtlNormTokens ? WideCtl : 0U) |
                           (terms.kv ? PlainKv : 0U) |
                           (terms.output ? PlainOutput : 0U) |
                           (terms.experts ? ExpertDelta : 0U);
      const auto& f = e.lf[ip];
      frame.emplace(e, ss, ip, idx, e.w->layers[ip], f, programs.visits[idx],
                    msg, terms.kv, f.oproj && !terms.output, inputs.table());
      const auto& program = (*programs.layers[v])[key].launches;
      auto ops = std::span(program.ops);
      const auto cut = std::min(program.expert_start, ops.size());
      tail = ops.subspan(cut);
      core::plan::ExecutePlan(
          ops.first(cut), &frame.value(), [&] { return fork(); },
          [&] { return join(); });
    }
    void experts() { core::plan::ExecutePlan(tail, &frame.value()); }
    void end(const core::plan::BoundLaunch& op) {
      e.Tap(op.layer, "l_out");
      const auto ip = e.cfg->PhysOfVisit(op.layer);
      if (op.layer + 1 < e.cfg->n_visits && e.MaybeYield(e.run, true) &&
          e.cfg->VisitSlot(op.layer, ip) != ip && ip + 1 < e.cfg->core_end) {
        fork();
        e.PrefillMessage(ip + 1, bank_size, e.T >= kMsgInvTokens);
      }
    }
  };
  struct PrefillHead {
    Impl& e;
    Session& ss;
    Drafter* drafter;
    const PrefillInputs& inputs;
    const float* x;
    int n;
    std::size_t offset;
    bool interior;
    void mix() {
      auto st = e.States(e.cur);
      for (int i = 0; i < st.n; ++i)
        st.ptr[i] += offset;
      kk::Mix(e.s, st, e.DF(e.w->output_res_query), 1, kEmbd, n, e.mixf,
              e.cfg->rms_eps, nullptr);
    }
    void norm() {
      kk::RmsNorm(e.s, e.mixf, kEmbd, e.DF(e.w->output_norm), e.hn, kEmbd,
                  kEmbd, n, e.cfg->rms_eps);
    }
    void capture() {
      e.CaptureFeature(e.s, e.hn, e.T, 3, inputs.features.get());
    }
    void inject() {
      std::vector<Drafter::InjectCapture> checkpoints;
      if (interior)
        for (const auto& cp : *e.ubatch_cps)
          if (cp.draft_f)
            checkpoints.push_back({cp.local_t - 1, cp.draft_f});
      drafter->Inject(e.s, ss.draft_, inputs.features.get(), e.pos0, e.T,
                      checkpoints);
    }
    int vocab() const { return static_cast<int>(e.cfg->n_vocab_text); }
    void project() {
      e.head_matrix.Run(e.s, x, kEmbd, e.logits_d, vocab(), n, vocab());
    }
    void terms() {
      const auto table = inputs.table();
      e.Project(e.head_terms, e.s, {&table, 1}, kEmbd, n,
                {{x, e.logits_d, vocab(), vocab()}});
    }
    void softcap() {
      kk::Softcap(e.s, e.logits_d, static_cast<std::int64_t>(n) * vocab(),
                  e.cfg->logit_softcap);
    }
  };
  void PreparePlans() {
    auto next = std::make_shared<PrefillPrograms>(MakePrefillPlans());
    PrepareDecodePlans();
    prefill = std::move(next);
  }
  PrefillPrograms MakePrefillPlans() {
    using namespace core::plan;
    using L = PrefillLayer;
    using P = PrefillPass;
    using H = PrefillHead;
    static const KernelTable visit_kernels{
        {"Mix", FamilyKernel<L, &L::mix>},
        {"MixStates", FamilyKernel<L, &L::mix_states<false>>},
        {"CtlNorm", FamilyKernel<L, &L::controller<false, true>>},
        {"CtlPrefill", FamilyKernel<L, &L::controller<false, false>>},
        {"RmsNorm", FamilyKernel<L, &L::rms>},
        {"GemmDense", FamilyKernel<L, &L::dense>},
        {"SplitBf16", FamilyKernel<L, &L::split>},
        {"GemmBf16WmmaMulti", FamilyKernel<L, &L::multi>},
        {"Gemm", FamilyKernel<L, &L::gemm>},
        {"SkinnyPrefill", FamilyKernel<L, &L::tiny<true>>},
        {"TinyGemm", FamilyKernel<L, &L::tiny<false>>},
        {"InputTerms", FamilyKernel<L, &L::input_terms>},
        {"KvarnPack", FamilyKernel<L, &L::kv_pack>},
        {"AttnPrefill", FamilyKernel<L, &L::attention>},
        {"KvarnQuantizeGroups", FamilyKernel<L, &L::quantize>},
        {"KvarnStoreChunk", FamilyKernel<L, &L::store>},
        {"CaptureHistory", FamilyKernel<L, &L::checkpoint<false>>},
        {"CapturePartials", FamilyKernel<L, &L::checkpoint<true>>},
        {"ConvStateUpdate", FamilyKernel<L, &L::update>},
        {"OutputDense", FamilyKernel<L, &L::output_dense>},
        {"OutputPlanes", FamilyKernel<L, &L::output_planes>},
        {"OutputWmma", FamilyKernel<L, &L::output_wmma>},
        {"OutputGemm", FamilyKernel<L, &L::output_gemm>},
        {"OutputTerms", FamilyKernel<L, &L::output_terms>},
        {"Conv", FamilyKernel<L, &L::conv>},
        {"SaveBlock", FamilyKernel<L, &L::save_block>},
        {"ConvAdd", FamilyKernel<L, &L::conv_add>},
        {"CancelPoint", FamilyKernel<L, &L::cancel>},
        {"FfnMixStates", FamilyKernel<L, &L::mix_states<true>>},
        {"FfnMix", FamilyKernel<L, &L::ffn_mix>},
        {"FfnCtlNorm", FamilyKernel<L, &L::controller<true, true>>},
        {"FfnCtl", FamilyKernel<L, &L::controller<true, false>>},
        {"FfnRms", FamilyKernel<L, &L::ffn_rms>},
        {"RouterPrefill", FamilyKernel<L, &L::router>},
        {"TopkPrefill", FamilyKernel<L, &L::topk<true>>},
        {"RouterTopK", FamilyKernel<L, &L::topk<false>>},
        {"AdaptedExperts", FamilyKernel<L, &L::adapted>},
        {"MoeRoute", FamilyKernel<L, &L::route>},
        {"ExpertPlanes", FamilyKernel<L, &L::expert_planes>},

        {"MoeGuBf16Wmma", FamilyKernel<L, &L::bf_gate>},
        {"MoeGuPrefill", FamilyKernel<L, &L::gate>},
        {"MoeDownBf16Wmma", FamilyKernel<L, &L::bf_down>},
        {"MoeDownPrefill", FamilyKernel<L, &L::down>},
        {"RouteBuild", FamilyKernel<L, &L::route_build>},
        {"MoeGate", FamilyKernel<L, &L::expert_gemm<false>>},
        {"MoeDown", FamilyKernel<L, &L::expert_gemm<true>>},
        {"Situ", FamilyKernel<L, &L::situ>},
        {"MoeCombine", FamilyKernel<L, &L::combine>},
        {"MoeTail", FamilyKernel<L, &L::tail>},
        {"Add", FamilyKernel<L, &L::add>},
    };
    static const KernelTable pass_kernels{
        {"EmbedRows", FamilyKernel<P, &P::embed>},
        {"EmbeddingNorm", FamilyKernel<P, &P::norm>},
        {"InputRows", FamilyKernel<P, &P::images>},
        {"DenseItems", FamilyKernel<P, &P::items>},
        {"SavePrelude", FamilyKernel<P, &P::save>},
        {"RestorePrelude", FamilyKernel<P, &P::restore>},
        {"FirstMessage", FamilyKernel<P, &P::message>},
        {"NextMessage", FamilyKernel<P, &P::message>},
        {"ExpertTail", FamilyKernel<P, &P::experts>},
        {"DraftFeature", FamilyKernel<P, &P::capture>},
        {"Layer", FamilyKernel<P, &P::layer>},
        {"VisitEnd", FamilyKernel<P, &P::end>},
    };
    static const KernelTable head_kernels{
        {"HeadGemm", FamilyKernel<H, &H::project>},
        {"HeadTerms", FamilyKernel<H, &H::terms>},
        {"Softcap", FamilyKernel<H, &H::softcap>},
        {"HeadMix", FamilyKernel<H, &H::mix>},
        {"HeadNorm", FamilyKernel<H, &H::norm>},
        {"DraftCapture", FamilyKernel<H, &H::capture>},
        {"DraftInject", FamilyKernel<H, &H::inject>},
    };
    std::array<BoundList, 2> pass;
    for (unsigned i = 0; i < pass.size(); ++i)
      pass[i] =
          BuildPlan(PrefillPassList(*cfg, bool(dsp), i != 0), pass_kernels);
    auto input =
        BuildPlan(PrefillHeadList(false, bool(dsp), false), head_kernels);
    auto output = BuildPlan(PrefillHeadList(true, false, !head_terms.empty()),
                            head_kernels);
    std::vector<VisitOperands> visits(cfg->n_visits);
    for (unsigned i = 0; i < cfg->n_visits; ++i) {
      auto v = MakeVisitOperands(i);
      visits[v.slot] = v;
    }
    decltype(PrefillPrograms::layers) layers;
    for (unsigned v = 0; v < cfg->n_visits; ++v) {
      const auto ip = cfg->PhysOfVisit(v);
      const auto& f = lf[ip];
      const bool loop = cfg->VisitSlot(v, ip) != ip;
      const unsigned mask =
          (ctl_half && loop && (f.proj || f.moe >= 0) ? WideCtl : 0U) |
          (loop && f.proj && !w->layers[ip].is_global && !f.inputs.empty()
               ? PlainKv
               : 0U) |
          (f.oproj && !f.output.empty() ? PlainOutput : 0U) |
          (f.expert_terms() ? ExpertDelta : 0U);
      layers.push_back(std::make_unique<PrefillCache>(
          mask, [](unsigned key) { return key; },
          [&](unsigned key) {
            std::size_t cut;
            auto list =
                PrefillVisitList(*w, v, f, IsKvarn(eng->kv_), !f.inputs.empty(),
                                 !f.output.empty(), key, &cut);
            return VisitProgram{BuildPlan(std::move(list), visit_kernels), cut};
          }));
    }
    return {std::move(layers), std::move(pass),   std::move(input),
            std::move(output), std::move(visits), dsp};
  }

  // ---- one ubatch ----
  void Ubatch(const PrefillPrograms& programs, const PrefillInputs& inputs,
              Session& ss, std::span<const std::int32_t> tok, int first_idx,
              bool last_ubatch, const LogitsSink& sink,
              YieldRun* yr = nullptr) {
    T = static_cast<int>(tok.size());
    pos0 = static_cast<int>(ss.pos_);
    run = yr;
    Check(hipMemcpyAsync(tok_d, tok.data(), tok.size() * 4,
                         hipMemcpyHostToDevice, s),
          "token copy");
    nblocks = 0;
    PrefillPass pass{*this, ss, programs, inputs, first_idx};
    core::plan::ExecutePlan(
        programs.trunk[T >= kMsgInvTokens], &pass, [&] { return pass.fork(); },
        [&] { return pass.join(); });
    ss.pos_ += T;
    const bool has_cps = ubatch_cps != nullptr && !ubatch_cps->empty();
    bool has_interior = false, has_at_end = false;
    if (has_cps) {
      for (const auto& cp : *ubatch_cps) {
        if (cp.local_t < T)
          has_interior = true;
        else
          has_at_end = true;
      }
    }
    if (!last_ubatch && !sink && !programs.drafter && !has_cps)
      return;

    // output: attention-residual mix, norm, lm head, soft cap, crop
    const bool need_all = programs.drafter || sink || has_interior;
    const int out_n = need_all ? T : 1;
    const std::size_t out_off =
        need_all ? 0 : static_cast<std::size_t>(T - 1) * kEmbd;
    PrefillHead head{*this,   ss,          programs.drafter.get(),
                     inputs,  hn,          out_n,
                     out_off, has_interior};
    core::plan::ExecutePlan(programs.head_input, &head);
    if (!last_ubatch && !sink && !has_cps)
      return;
    const int V = static_cast<int>(cfg->n_vocab_text);
    auto chunk = [&](const float* src_hn, int n, std::vector<float>* host) {
      head.x = src_hn;
      head.n = n;
      core::plan::ExecutePlan(programs.head_output, &head);
      host->resize(static_cast<std::size_t>(n) * V);
      Check(hipMemcpyAsync(host->data(), logits_d, host->size() * 4,
                           hipMemcpyDeviceToHost, s),
            "logits copy");
      Check(hipStreamSynchronize(s), "logits sync");
    };
    std::vector<float> host;
    if (sink) {
      for (int a = 0; a < T; a += kLogitChunk) {
        const int n = std::min(kLogitChunk, T - a);
        chunk(hn + static_cast<std::size_t>(a) * kEmbd, n, &host);
        sink(static_cast<std::size_t>(first_idx + a), n, host.data());
        if (has_interior) {
          for (auto& cp : *ubatch_cps) {
            const int r = cp.local_t - 1;
            if (cp.local_t < T && r >= a && r < a + n)
              cp.logits.assign(
                  host.begin() + static_cast<std::ptrdiff_t>(r - a) * V,
                  host.begin() + static_cast<std::ptrdiff_t>(r - a + 1) * V);
          }
        }
        if ((last_ubatch || has_at_end) && a + n == T)
          ss.logits_.assign(host.end() - V, host.end());
        ss.logits_stale_ = false;
      }
    } else if (has_interior) {
      // Pack every interior checkpoint's final hidden row (and the ubatch end
      // row when needed) so the LM head weights are read once.
      std::vector<UbatchCheckpoint*> interior_ptrs;
      int n_out = 0;
      for (auto& cp : *ubatch_cps) {
        if (cp.local_t < T) {
          Check(hipMemcpyAsync(
                    mixf + static_cast<std::size_t>(n_out) * kEmbd,
                    hn + static_cast<std::size_t>(cp.local_t - 1) * kEmbd,
                    kEmbd * sizeof(float), hipMemcpyDeviceToDevice, s),
                "cp hn copy");
          interior_ptrs.push_back(&cp);
          ++n_out;
        }
      }
      const bool need_end = last_ubatch || has_at_end;
      if (need_end) {
        Check(hipMemcpyAsync(mixf + static_cast<std::size_t>(n_out) * kEmbd,
                             hn + static_cast<std::size_t>(T - 1) * kEmbd,
                             kEmbd * sizeof(float), hipMemcpyDeviceToDevice, s),
              "cp end hn copy");
        ++n_out;
      }
      chunk(mixf, n_out, &host);
      for (std::size_t i = 0; i < interior_ptrs.size(); ++i)
        interior_ptrs[i]->logits.assign(
            host.begin() + static_cast<std::ptrdiff_t>(i) * V,
            host.begin() + static_cast<std::ptrdiff_t>(i + 1) * V);
      if (need_end) {
        ss.logits_.assign(host.end() - V, host.end());
        ss.logits_stale_ = false;
      }
    } else {
      chunk(hn + static_cast<std::size_t>(need_all ? T - 1 : 0) * kEmbd, 1,
            &host);
      ss.logits_ = std::move(host);
      ss.logits_stale_ = false;
    }
  }
};

// ---------------------------------------------------------------------------------------------
Session::~Session() = default;

const std::vector<float>& Session::logits() const {
  if (logits_stale_) {
    // The step that left them synchronized its stream.
    const std::shared_lock<std::shared_mutex> gate(CaptureGate());
    logits_.resize(vocab_);
    Check(
        hipMemcpy(logits_.data(), dlogits_, vocab_ * 4, hipMemcpyDeviceToHost),
        "logits copy");
    logits_stale_ = false;
  }
  return logits_;
}

// Session's row state (EnsureRows, BackRows, PrepareRestore, ...) is in
// session_rows.cpp: host code the CPU cache tests share.

Engine::~Engine() = default;

std::unique_ptr<Engine> Engine::Create(
    std::shared_ptr<const core::GgufReader> reader, std::uint32_t max_context,
    std::string* error, KvType kv, DensePrecision dense,
    std::optional<std::size_t> sessions) {
  try {
    auto e = std::unique_ptr<Engine>(new Engine());
    e->configured_batch_ = sessions.has_value();
    e->capacities_ = core::Capacities::FromRows(
        sessions.value_or(kMaxVerifyRows), e->ubatch_, 0, max_context);
    e->kv_ = kv;
    e->kvarn_ = KvarnFormatOf(kv);
    std::string why;
    auto bound = Inkling2Weights::Bind(*reader, &why);
    if (!bound) {
      if (error)
        *error = "inkling2: " + why;
      return nullptr;
    }
    e->weights_ = std::move(*bound);
    if (dense == DensePrecision::kQ8_0)
      e->dense_q8_tensors_ = RetypeDenseToQ8_0(e->weights_);
    e->reader_ = std::move(reader);
    int dev = 0;
    Check(hipGetDevice(&dev), "device");
    hipDeviceProp_t prop{};
    Check(hipGetDeviceProperties(&prop, dev), "device properties");
    if (prop.warpSize != 32)
      throw std::runtime_error("inkling2: wave32 device required");
    {
      // Session state: demand-mapped pages where the device has virtual
      // memory management, whole otherwise.
      std::string reason;
      e->pages_ = mem::StatePages::Create(
          mem::CreateHipPageBackend(dev, true, &CaptureGate(), &reason));
      std::fprintf(stderr, "inkling2: session state %s%s%s\n",
                   e->pages_->demand() ? "demand-mapped" : "allocated whole",
                   reason.empty() ? "" : ": ", reason.c_str());
    }
    e->impl_ = std::make_unique<Impl>();
    e->impl_->s = nullptr;
    {
      const auto start = std::chrono::steady_clock::now();
      e->impl_->dw.Upload(*e->reader_, e->weights_, &e->weight_bytes_);
      if (e->dense_q8_tensors_ != 0) {
        const std::chrono::duration<double> took =
            std::chrono::steady_clock::now() - start;
        std::fprintf(stderr,
                     "inkling2: %zu dense matrices quantized from BF16 to "
                     "Q8_0 at load; weights %.2f GiB, upload %.1f s\n",
                     e->dense_q8_tensors_,
                     static_cast<double>(e->weight_bytes_) / (1ull << 30),
                     took.count());
      }
    }
    e->impl_->Init(e.get());
    // Init read the small tensors it converts (router, loop controllers, bias
    // tables) through the mapping; nothing reads it again. Drop those pages
    // from the process (a later read would refault them from the file).
    for (const auto& region : e->reader_->GetMappedRegions())
      platform::ReleaseMappedPages(region.data, region.size);
    e->CalibrateDecodePrefetch();
    return e;
  } catch (const std::exception& ex) {
    if (error)
      *error = ex.what();
    return nullptr;
  }
}

void Engine::CalibrateDecodePrefetch() {
  Impl& I = *impl_;
  // Replayed one-session decode steps of a scratch session, as in serving:
  // the prefetch's cost is its cross-stream waits inside the graph. Alternate
  // the layouts and keep each one's fastest step; the first round captures
  // the graphs and is not timed. The layouts' logits are identical (the
  // prefetch only warms the cache), so the choice changes only speed.
  auto session = NewSession();
  double best[2] = {std::numeric_limits<double>::infinity(),
                    std::numeric_limits<double>::infinity()};
  std::int32_t token = 0;
  for (int round = 0; round < 4; ++round) {
    for (int layout = 0; layout < 2; ++layout) {
      I.decode_prefetch = layout == 1;
      std::int32_t argmax = 0;
      const auto start = std::chrono::steady_clock::now();
      Step(*session, token, &argmax);
      const std::chrono::duration<double> elapsed =
          std::chrono::steady_clock::now() - start;
      token = argmax;
      if (round > 0)
        best[layout] = std::min(best[layout], elapsed.count());
    }
  }
  // A tie keeps the plain layout. Drop only the losing layout's graph so the
  // winning short-context graph stays ready.
  I.decode_prefetch = best[1] < best[0];
  const Impl::GraphKey lose_key{2048, 1, false, false, !I.decode_prefetch};
  if (auto it = I.graphs.find(lose_key); it != I.graphs.end()) {
    (void)hipGraphExecDestroy(it->second);
    I.graphs.erase(it);
  }
  std::fprintf(stderr,
               "inkling2: decode weight prefetch %s (step %.2f ms with it, "
               "%.2f ms without)\n",
               I.decode_prefetch ? "on" : "off", best[1] * 1e3, best[0] * 1e3);
}

Engine::StateLayout Engine::DeclareState() const {
  StateLayout layout;
  auto& state = layout.state;
  const std::size_t kv_row = static_cast<std::size_t>(kKV) * 2;  // f16
  const std::size_t ring = 1024 + ubatch_;
  for (int i = 0; i < 48; ++i) {
    const int phys = i < 24 ? i : 6 + (i - 24) % 12;
    if (weights_.config.global_layer[phys] && IsKvarn(kv_)) {
      // KVarN: the FP16 planes (sink and tail ring) and the records, backed
      // in 1 KiB sub-rows as groups end (kvarn_layout.hpp).
      layout.k[i] = state.Fixed(kKvarnPlaneBytes);
      layout.v[i] = state.Fixed(kKvarnPlaneBytes);
      layout.rec[i] = state.Context(
          {.row_bytes = kKvarnSubRowBytes,
           .rows = KvarnRegionSubRows(kvarn_, capacities_.context)});
    } else if (weights_.config.global_layer[phys]) {
      // Global visits keep every position: rows backed as they are written.
      layout.k[i] =
          state.Context({.row_bytes = kv_row, .rows = capacities_.context});
      layout.v[i] =
          state.Context({.row_bytes = kv_row, .rows = capacities_.context});
    } else {
      // Window visits keep a ring of window + one ubatch rows.
      layout.k[i] = state.Fixed(kv_row * ring);
      layout.v[i] = state.Fixed(kv_row * ring);
    }
    layout.conv[i] =
        state.Fixed(static_cast<std::size_t>(kConvChannels) * 3 * 4);
  }
  layout.table = state.Fixed(48 * sizeof(fs::SlotEntry));
  layout.logits =
      state.Fixed(static_cast<std::size_t>(weights_.config.n_vocab_text) * 4);
  if (impl_ != nullptr && impl_->dsp) {
    for (int l = 0; l < 3; ++l) {
      if (Drafter::WindowLayer(l)) {
        layout.dk[l] = state.Fixed(kv_row * ring);
        layout.dv[l] = state.Fixed(kv_row * ring);
      } else {
        layout.dk[l] =
            state.Context({.row_bytes = kv_row, .rows = capacities_.context});
        layout.dv[l] =
            state.Context({.row_bytes = kv_row, .rows = capacities_.context});
      }
    }
    layout.df = state.Fixed(2304 * 4);
  }
  return layout;
}

std::size_t Engine::session_bytes() const {
  return DeclareState().state.Bytes(mem::StateBytes::kSize);
}

std::size_t Engine::demand_mapped_bytes() const {
  if (!demand_mapped())
    return 0;
  return DeclareState().state.ContextBytes(mem::StateBytes::kSize);
}

bool Engine::demand_mapped() const {
  return pages_ != nullptr && pages_->demand();
}

std::size_t Engine::context_regions() const {
  std::size_t n = 0;
  for (const auto& b : DeclareState().state.buffers())
    n += b.kind == mem::StateKind::kContext ? 1 : 0;
  return n;
}

std::size_t Engine::context_pages() const {
  return DeclareState().state.ContextBytes(mem::StateBytes::kPages) /
         mem::kPageBytes;
}

std::size_t Engine::block_rows() const {
  return IsKvarn(kv_) ? kvarn_.tokens_per_page : std::size_t{1024};
}

std::size_t Engine::pages_per_block() const {
  if (!IsKvarn(kv_))
    return context_regions();
  // One page of each record region; the FP16 regions (the drafter's global
  // layer) take a page per 1,024 rows of the block.
  std::size_t records = 0, rows = 0;
  for (int i = 0; i < 48; ++i) {
    const int phys = i < 24 ? i : 6 + (i - 24) % 12;
    records += weights_.config.global_layer[phys] ? 1 : 0;
  }
  rows = context_regions() - records;
  return records + rows * ((kvarn_.tokens_per_page + 1023) / 1024);
}

std::unique_ptr<Session> Engine::NewSession() {
  std::unique_ptr<Session> s(new Session());
  const StateLayout layout = DeclareState();
  std::string error;
  // The backend takes the capture gate around its HIP calls.
  s->state_ = mem::SessionState::Create(layout.state, pages_, &error);
  if (!s->state_)
    throw std::runtime_error("inkling2: session state: " + error);
  const auto& state = *s->state_;
  s->bytes_ = state.allocated_bytes();
  const std::size_t ring = 1024 + ubatch_;
  fs::SlotEntry host[48];
  s->kv_ = kv_;
  s->kvarn_ = kvarn_;
  for (int i = 0; i < 48; ++i) {
    const int phys = i < 24 ? i : 6 + (i - 24) % 12;
    auto& sl = s->slots_[i];
    sl.global = weights_.config.global_layer[phys];
    sl.rows = sl.global ? capacities_.context : ring;
    sl.k = state.data(layout.k[i]);
    sl.v = state.data(layout.v[i]);
    sl.conv = state.data<float>(layout.conv[i]);
    if (sl.global && IsKvarn(kv_)) {
      sl.rows = kKvarnPlaneRows;
      sl.rec = state.data(layout.rec[i]);
      s->regions_.push_back(state.region(layout.rec[i]));
      s->kvarn_regions_.push_back(state.region(layout.rec[i]));
      s->stream_regions_[2 * i] = state.region(layout.rec[i]);
      host[i] = {sl.k, sl.v, sl.conv, static_cast<int>(sl.rows), 1, sl.rec};
      continue;
    }
    if (sl.global) {
      s->regions_.push_back(state.region(layout.k[i]));
      s->regions_.push_back(state.region(layout.v[i]));
      s->stream_regions_[2 * i] = state.region(layout.k[i]);
      s->stream_regions_[2 * i + 1] = state.region(layout.v[i]);
    }
    host[i] = {sl.k, sl.v, sl.conv, static_cast<int>(sl.rows), 0, nullptr};
  }
  s->tbl_ = state.data(layout.table);
  s->dlogits_ = state.data<float>(layout.logits);
  s->vocab_ = weights_.config.n_vocab_text;
  if (impl_->dsp) {
    for (int l = 0; l < 3; ++l) {
      s->draft_.k[l] = state.data(layout.dk[l]);
      s->draft_.v[l] = state.data(layout.dv[l]);
      s->draft_.cap[l] = Drafter::WindowLayer(l) ? ring : capacities_.context;
      if (!Drafter::WindowLayer(l)) {
        s->regions_.push_back(state.region(layout.dk[l]));
        s->regions_.push_back(state.region(layout.dv[l]));
        s->stream_regions_[2 * (48 + l)] = state.region(layout.dk[l]);
        s->stream_regions_[2 * (48 + l) + 1] = state.region(layout.dv[l]);
      }
    }
    s->draft_.f = state.data<float>(layout.df);
  }
  {
    const std::shared_lock<std::shared_mutex> gate(CaptureGate());
    Check(hipMemcpy(s->tbl_, host, sizeof host, hipMemcpyHostToDevice),
          "slot table");
  }
  Reset(*s);
  return s;
}

void Engine::Reset(Session& s) {
  {
    const std::shared_lock<std::shared_mutex> gate(CaptureGate());
    for (auto& sl : s.slots_)
      Check(hipMemset(sl.conv, 0, kConvChannels * 3 * 4), "conv reset");
  }
  s.pos_ = 0;
  s.logits_.clear();
  s.logits_stale_ = false;
  s.kvarn_tail_ = KvarnResetTail();
  s.draft_.valid = 0;
  s.draft_.first = 0;
  s.draft_.f_pos = static_cast<std::size_t>(-1);
}

bool Engine::batch_capable() const {
  return impl_->BatchCapable();
}

void Engine::DecodeBatch(std::span<Session* const> sessions,
                         std::span<const std::int32_t> tokens) {
  if (sessions.size() != tokens.size() || sessions.size() > capacities_.batch)
    throw std::runtime_error("inkling2: bad decode batch");
  const std::lock_guard lock(mutex_);
  for (std::size_t i = 0; i < sessions.size(); ++i) {
    Session& s = *sessions[i];
    for (std::size_t j = 0; j < i; ++j)
      if (sessions[j] == &s)
        throw std::runtime_error("inkling2: duplicate session in decode batch");
    if (s.pos_ + 1 > capacities_.context)
      throw std::runtime_error("inkling2: context exhausted");
    if (tokens[i] < 0 ||
        static_cast<std::uint32_t>(tokens[i]) >= weights_.config.n_vocab_text)
      throw std::runtime_error("inkling2: token id out of range");
  }
  for (std::size_t i = 0; i < sessions.size(); ++i) {
    Session& s = *sessions[i];
    if (s.hooks_ != nullptr)
      s.hooks_->BeforeWrite(s.pos_, s.pos_ + 1);
    s.BackRows(s.pos_, s.pos_ + 1, false);
  }
  if (sessions.size() >= 2 && batch_capable()) {
    std::vector<std::vector<float>*> outs(sessions.size());
    for (std::size_t i = 0; i < sessions.size(); ++i)
      outs[i] = &sessions[i]->logits_;
    impl_->DecodeN(sessions.data(), tokens.data(), outs.data(),
                   static_cast<int>(sessions.size()));
    return;
  }
  for (std::size_t i = 0; i < sessions.size(); ++i)
    impl_->Decode(*sessions[i], tokens[i], &sessions[i]->logits_);
}

void Engine::DecodeBatchRows(std::span<Session* const> sessions,
                             std::span<const std::int32_t> tokens,
                             std::span<const bool> host,
                             std::span<const float>* rows, std::int32_t* argmax,
                             std::span<const LinearSample> linear,
                             std::int32_t* sampled) {
  if (!batch_capable() || sessions.empty() ||
      sessions.size() != tokens.size() || host.size() != sessions.size() ||
      sessions.size() > capacities_.batch ||
      (!linear.empty() && linear.size() != sessions.size()))
    throw std::runtime_error("inkling2: bad decode batch");
  const std::lock_guard lock(mutex_);
  for (std::size_t i = 0; i < sessions.size(); ++i) {
    Session& s = *sessions[i];
    for (std::size_t j = 0; j < i; ++j)
      if (sessions[j] == &s)
        throw std::runtime_error("inkling2: duplicate session in decode batch");
    if (s.pos_ + 1 > capacities_.context)
      throw std::runtime_error("inkling2: context exhausted");
    if (tokens[i] < 0 ||
        static_cast<std::uint32_t>(tokens[i]) >= weights_.config.n_vocab_text)
      throw std::runtime_error("inkling2: token id out of range");
  }
  for (std::size_t i = 0; i < sessions.size(); ++i) {
    Session& s = *sessions[i];
    if (s.hooks_ != nullptr)
      s.hooks_->BeforeWrite(s.pos_, s.pos_ + 1);
    s.BackRows(s.pos_, s.pos_ + 1, false);
  }
  std::vector<std::vector<float>*> outs(sessions.size());
  impl_->DecodeN(sessions.data(), tokens.data(), outs.data(),
                 static_cast<int>(sessions.size()), argmax, host.data(), linear,
                 sampled);
  if (rows != nullptr)
    *rows = {impl_->h_rows, sessions.size() * weights_.config.n_vocab_text};
}

std::size_t Engine::VerifyRows(const Session& s) const {
  if (!batch_capable())
    return 1;
  const auto bucket = [](std::size_t pos) {
    std::size_t c = 2048;
    while (c < pos + 1)
      c *= 2;
    return c;
  };
  std::size_t n = 1;
  while (n < kMaxVerifyRows && s.pos_ + n < capacities_.context &&
         bucket(s.pos_ + n) == bucket(s.pos_))
    ++n;
  return n;
}

void Engine::Verify(Session& s, std::span<const std::int32_t> tokens,
                    std::span<const float>* logits, std::int32_t* argmax,
                    std::span<const LinearSample> linear,
                    std::int32_t* sampled) {
  Session* sp = &s;
  const std::size_t n = tokens.size();
  VerifyBatch(std::span<Session* const>(&sp, 1),
              std::span<const std::size_t>(&n, 1), tokens, logits, argmax,
              linear, sampled);
}

void Engine::VerifyBatch(std::span<Session* const> sessions,
                         std::span<const std::size_t> counts,
                         std::span<const std::int32_t> tokens,
                         std::span<const float>* logits, std::int32_t* argmax,
                         std::span<const LinearSample> linear,
                         std::int32_t* sampled) {
  const std::lock_guard lock(mutex_);
  std::size_t total = 0;
  if (sessions.empty() || sessions.size() != counts.size())
    throw std::runtime_error("inkling2: bad verification batch");
  for (std::size_t g = 0; g < sessions.size(); ++g) {
    for (std::size_t h = 0; h < g; ++h)
      if (sessions[h] == sessions[g])
        throw std::runtime_error(
            "inkling2: duplicate session in verification batch");
    if (counts[g] == 0 || counts[g] > VerifyRows(*sessions[g]))
      throw std::runtime_error("inkling2: bad verification width");
    total += counts[g];
  }
  if (total != tokens.size() ||
      total > (sessions.size() == 1 ? kMaxVerifyRows : kMaxBatchVerifyRows) ||
      (!linear.empty() && linear.size() != total))
    throw std::runtime_error("inkling2: bad verification width");
  for (auto t : tokens)
    if (t < 0 || static_cast<std::uint32_t>(t) >= weights_.config.n_vocab_text)
      throw std::runtime_error("inkling2: token id out of range");
  int cnt[kMaxVerifyRows] = {};
  std::size_t row0 = 0;
  for (std::size_t g = 0; g < sessions.size(); ++g) {
    Session& s = *sessions[g];
    if (s.hooks_ != nullptr)
      s.hooks_->BeforeWrite(s.pos_, s.pos_ + counts[g]);
    s.BackRows(s.pos_, s.pos_ + counts[g], false);
    cnt[g] = static_cast<int>(counts[g]);
    s.verify_rows_ = counts[g];
    s.verify_row0_ = row0;
    row0 += counts[g];
  }
  impl_->VerifyN(sessions.data(), cnt, static_cast<int>(sessions.size()),
                 tokens.data(), logits, argmax, linear, sampled);
}

void Engine::ReadVerifyRows(std::size_t first, std::size_t count,
                            std::span<const float>* out) {
  const std::lock_guard lock(mutex_);
  const std::size_t V = weights_.config.n_vocab_text;
  const auto rows = static_cast<std::size_t>(impl_->decode_rows);
  if (count == 0 || first > rows || count > rows - first)
    throw std::runtime_error("inkling2: bad verify row read");
  const std::shared_lock<std::shared_mutex> gate(CaptureGate());
  Check(hipMemcpyAsync(impl_->h_rows + first * V, impl_->logits_d + first * V,
                       count * V * sizeof(float), hipMemcpyDeviceToHost,
                       impl_->ds),
        "verify row read");
  Check(hipStreamSynchronize(impl_->ds), "verify row read");
  *out = {impl_->h_rows + first * V, count * V};
}

void Engine::CommitVerify(Session& s, std::size_t keep,
                          std::span<const float> logits) {
  Session* sp = &s;
  CommitVerifyBatch(std::span<Session* const>(&sp, 1),
                    std::span<const std::size_t>(&keep, 1),
                    std::span<const std::span<const float>>(&logits, 1));
}

void Engine::CommitVerifyBatch(std::span<Session* const> sessions,
                               std::span<const std::size_t> keeps,
                               std::span<const std::span<const float>> logits) {
  const std::lock_guard lock(mutex_);
  const std::size_t V = weights_.config.n_vocab_text;
  if (sessions.size() != keeps.size() || sessions.size() != logits.size() ||
      sessions.size() > kMaxVerifyRows)
    throw std::runtime_error("inkling2: bad verification commit");
  int keep_i[kMaxVerifyRows], row0_i[kMaxVerifyRows];
  for (std::size_t g = 0; g < sessions.size(); ++g) {
    Session& s = *sessions[g];
    const std::size_t keep = keeps[g];
    if (keep == 0 || keep > s.verify_rows_ ||
        (!logits[g].empty() && logits[g].size() < keep * V))
      throw std::runtime_error("inkling2: bad verification commit");
    for (std::size_t h = 0; h < g; ++h)
      if (sessions[h] == &s)
        throw std::runtime_error("inkling2: bad verification commit");
  }
  for (std::size_t g = 0; g < sessions.size(); ++g) {
    Session& s = *sessions[g];
    const std::size_t keep = keeps[g];
    const auto& lg = logits[g];
    if (lg.empty()) {
      Check(hipMemcpyAsync(s.dlogits_,
                           impl_->logits_d + (s.verify_row0_ + keep - 1) * V,
                           V * 4, hipMemcpyDeviceToDevice, impl_->ds),
            "logits copy");
      s.logits_stale_ = true;
    } else {
      s.logits_stale_ = false;
      s.logits_.assign(lg.begin() + static_cast<std::ptrdiff_t>((keep - 1) * V),
                       lg.begin() + static_cast<std::ptrdiff_t>(keep * V));
    }
    keep_i[g] = static_cast<int>(keep);
    row0_i[g] = static_cast<int>(s.verify_row0_);
  }
  impl_->CommitVerify(sessions.data(), keep_i, row0_i,
                      static_cast<int>(sessions.size()));
  for (auto* s : sessions) {
    s->verify_rows_ = 0;
    s->verify_row0_ = 0;
  }
}

bool Engine::AttachDrafter(const std::string& path, std::string* error,
                           DraftPrecision precision, std::uint32_t requested) {
  const std::lock_guard lock(mutex_);
  Impl& I = *impl_;
  const auto& w = weights_;
  // The drafter reads the anchor's embedding row and its proposal head from
  // the target (Q8_0 or BF16 each); its proposals are verified by batched
  // verification steps, which need batch_capable().
  if (!DraftTargetSupported(w.token_embd.type, w.output.type, error))
    return false;
  if (!I.BatchCapable()) {
    if (error)
      *error =
          "DSpark needs batched verification: every layer and the LM head "
          "need Q8_0/NVFP4 or BF16 kernels";
    return false;
  }
  if (configured_batch_ && capacities_.batch > dsp::kHeadSessions) {
    if (error)
      *error =
          "DSpark capacity exceeds the proposal block or head kernel shape";
    return false;
  }
  Drafter::Target t{};
  t.token_embd = I.D(w.token_embd);
  t.token_embd_type = static_cast<int>(w.token_embd.type);
  t.token_embd_norm = I.DF(w.token_embd_norm);
  t.output = I.D(w.output);
  t.output_type = static_cast<int>(w.output.type);
  t.vocab = static_cast<int>(w.config.n_vocab_text);
  t.eps = w.config.rms_eps;
  t.softcap = w.config.logit_softcap;
  auto d = Drafter::Open(path, t, error, precision, requested);
  if (!d)
    return false;
  {
    const std::shared_lock<std::shared_mutex> gate(CaptureGate());
    if (I.cp_draft_f == nullptr)
      I.cp_draft_f = I.NewBuf(kMaxPassCheckpoints * kEmbd);
  }
  if (I.prefill_features.empty())
    (void)I.AcquireFeatures();
  // the decode graphs gain the feature copies: capture them again
  I.DropGraphs();
  auto old_drafter = std::move(I.dsp);
  I.dsp = std::move(d);
  try {
    I.ShareDraftHeadLora();
    I.PreparePlans();
  } catch (const std::exception& ex) {
    I.dsp = std::move(old_drafter);
    if (error)
      *error = ex.what();
    return false;
  }
  capacities_.draft = requested;
  capacities_.batch =
      std::min<std::size_t>(capacities_.batch, dsp::kHeadSessions);
  if (old_drafter)
    weight_bytes_ -= old_drafter->weight_bytes();
  weight_bytes_ += I.dsp->weight_bytes();
  return true;
}

bool Engine::AttachLoras(std::span<const adapt::LoraSpec> specs,
                         std::string* error) {
  const std::lock_guard lock(mutex_);
  Impl& I = *impl_;
  if (specs.empty())
    return true;
  if (I.lora) {
    if (error)
      *error = "inkling2: LoRA adapters are already loaded";
    return false;
  }
  try {
    auto registry = std::make_shared<const adapt::LoraRegistry>(
        specs, AdaptationSchemaFor(weights_.config));
    const std::shared_lock<std::shared_mutex> gate(CaptureGate());
    std::string why;
    auto device = LoraDevice::Upload(
        registry, weights_.config.n_phys,
        64 * kernels::rocm::adapt::kTRowFloats * sizeof(float), &why, {},
        adapt::MatrixRole::kCount, hipMalloc, weights_.config.n_expert_used,
        I.decode_rows);
    if (!device) {
      if (error)
        *error = "inkling2: " + why;
      return false;
    }
    I.dpass.resize(I.decode_rows);
    const auto scratch_begin = I.scratch_allocs.size();
    I.lora = std::move(device);
    try {
      I.InitLora();
      I.ShareDraftHeadLora();
      I.PreparePlans();
    } catch (...) {
      for (auto& f : I.lf) {
        f.inputs = {};
        f.output = {};
        f.expert_gate = {};
        f.expert_down = {};
      }
      if (I.dsp)
        I.dsp->SetHeadDelta({});
      I.head_terms = {};
      I.main_terms = {};
      I.decode_terms = {};
      I.lora.reset();
      while (I.scratch_allocs.size() > scratch_begin) {
        (void)hipFree(I.scratch_allocs.back());
        I.scratch_allocs.pop_back();
      }
      throw;
    }
    I.lora->DescribeCapacity(capacities_);
    I.DropGraphs();
    return true;
  } catch (const std::exception& e) {
    if (error)
      *error = std::string("inkling2: ") + e.what();
    return false;
  }
}

std::shared_ptr<const adapt::LoraRegistry> Engine::loras() const {
  return impl_->lora ? impl_->lora->registry() : nullptr;
}

void Engine::ConfigureLora(Session& s,
                           std::shared_ptr<const adapt::SessionLoras> loras) {
  const std::lock_guard lock(mutex_);
  Impl& I = *impl_;
  if (!loras || loras->empty()) {
    if (s.lora_words_) {
      // Queued passes may still read the words.
      const std::shared_lock<std::shared_mutex> gate(CaptureGate());
      Check(hipStreamSynchronize(I.s), "lora words");
      Check(hipStreamSynchronize(I.ds), "lora words");
    }
    s.lora_.reset();
    s.lora_words_.reset();
    s.term_layout_.clear();
    s.head_term_ = false;
    return;
  }
  if (!I.lora)
    throw std::invalid_argument("no LoRA adapter is loaded (--lora)");
  if (s.lora_ && s.lora_words_ && s.lora_->identity == loras->identity)
    return;
  std::vector<bool> mask;
  const auto words = I.lora->Words(*loras, &mask);
  std::vector<Session::TermLayout> layout;
  for (unsigned layer = 0; layer < I.cfg->n_phys; ++layer) {
    const auto& f = I.lf[layer];
    layout.push_back(
        {f.inputs.Active(mask, 2), f.output.Active(mask),
         f.expert_gate.Active(mask) || f.expert_down.Active(mask)});
  }
  const std::size_t bytes = words.size() * sizeof(LoraWord);
  const std::shared_lock<std::shared_mutex> gate(CaptureGate());
  // Earlier passes may still read the old words.
  Check(hipStreamSynchronize(I.s), "lora words");
  Check(hipStreamSynchronize(I.ds), "lora words");
  std::shared_ptr<void> buffer;
  if (s.lora_words_.use_count() == 1) {
    buffer = s.lora_words_;
  } else {
    void* p = nullptr;
    Check(hipMalloc(&p, std::max<std::size_t>(bytes, sizeof(LoraWord))),
          "lora words");
    buffer = std::shared_ptr<void>(p, [](void* q) { (void)hipFree(q); });
  }
  Check(hipMemcpy(buffer.get(), words.data(), bytes, hipMemcpyHostToDevice),
        "lora words");
  s.lora_words_ = std::move(buffer);
  s.term_layout_ = std::move(layout);
  s.head_term_ = I.head_terms.Active(mask);
  s.lora_ = std::move(loras);
}

bool Engine::has_drafter() const {
  return impl_->dsp != nullptr;
}

bool Engine::DraftReady(const Session& s) const {
  return impl_->dsp != nullptr && Drafter::Ready(s.draft_, s.pos_);
}

int Engine::Propose(Session& s, std::int32_t anchor, int n, std::int32_t* out,
                    float* confidence, const Drafter::More& more,
                    const Drafter::Coupled* coupled) {
  const std::lock_guard lock(mutex_);
  if (!DraftReady(s))
    throw std::runtime_error("inkling2: no draft context at this position");
  if (anchor < 0 ||
      static_cast<std::uint32_t>(anchor) >= weights_.config.n_vocab_text)
    throw std::runtime_error("inkling2: token id out of range");
  const std::shared_lock<std::shared_mutex> gate(CaptureGate());
  impl_->draft_sessions[0] = &s;
  return impl_->dsp->Propose(impl_->ds, s.draft_, anchor, s.pos_, n, out,
                             confidence, more, coupled);
}

void Engine::ProposeBatch(std::span<ProposeRequest> requests) {
  const std::lock_guard lock(mutex_);
  if (requests.size() > static_cast<std::size_t>(dsp::kHeadSessions))
    throw std::runtime_error("inkling2: proposal batch too large");
  std::array<Drafter::Request, dsp::kHeadSessions> r{};
  for (std::size_t g = 0; g < requests.size(); ++g) {
    ProposeRequest& q = requests[g];
    if (!DraftReady(*q.session))
      throw std::runtime_error("inkling2: no draft context at this position");
    if (q.anchor < 0 ||
        static_cast<std::uint32_t>(q.anchor) >= weights_.config.n_vocab_text)
      throw std::runtime_error("inkling2: token id out of range");
    for (std::size_t h = 0; h < g; ++h)
      if (requests[h].session == q.session)
        throw std::runtime_error("inkling2: duplicate session in proposals");
    impl_->draft_sessions[g] = q.session;
    r[g] = {.st = &q.session->draft_,
            .anchor = q.anchor,
            .pos = q.session->pos_,
            .n = q.n,
            .out = q.out,
            .confidence = q.confidence,
            .more = q.more ? &q.more : nullptr,
            .coupled = q.coupled};
  }
  const std::shared_lock<std::shared_mutex> gate(CaptureGate());
  impl_->dsp->ProposeBatch(
      impl_->ds, std::span<Drafter::Request>(r.data(), requests.size()));
  for (std::size_t g = 0; g < requests.size(); ++g)
    requests[g].done = r[g].done;
}

void Engine::Step(Session& s, std::int32_t token, std::int32_t* argmax) {
  const std::lock_guard lock(mutex_);
  if (s.pos_ + 1 > capacities_.context)
    throw std::runtime_error("inkling2: context exhausted");
  if (token < 0 ||
      static_cast<std::uint32_t>(token) >= weights_.config.n_vocab_text)
    throw std::runtime_error("inkling2: token id out of range");
  if (s.hooks_ != nullptr)
    s.hooks_->BeforeWrite(s.pos_, s.pos_ + 1);
  s.BackRows(s.pos_, s.pos_ + 1, false);
  Session* sp = &s;
  std::vector<float>* none = nullptr;
  impl_->DecodeN(&sp, &token, &none, 1, argmax);
}

void Engine::Decode(Session& s, std::int32_t token) {
  const std::lock_guard lock(mutex_);
  if (s.pos_ + 1 > capacities_.context)
    throw std::runtime_error("inkling2: context exhausted");
  if (token < 0 ||
      static_cast<std::uint32_t>(token) >= weights_.config.n_vocab_text)
    throw std::runtime_error("inkling2: token id out of range");
  if (s.hooks_ != nullptr)
    s.hooks_->BeforeWrite(s.pos_, s.pos_ + 1);
  s.BackRows(s.pos_, s.pos_ + 1, false);
  impl_->Decode(s, token, &s.logits_);
}

void Engine::ReserveYieldSpill() {
  const std::lock_guard<std::mutex> lock(mutex_);
  impl_->EnsureSpill();
}

void Engine::Synchronize() {
  const std::shared_lock<std::shared_mutex> gate(CaptureGate());
  Check(hipStreamSynchronize(impl_->s), "synchronize");
}

bool Engine::CanCaptureInPass(std::size_t offset, std::size_t consumed,
                              std::size_t boundary) const {
  if (consumed == 0 || boundary <= offset || boundary >= offset + consumed)
    return false;
  const std::size_t u_idx = (boundary - offset - 1) / ubatch_;
  const std::size_t u_start = offset + u_idx * ubatch_;
  const std::size_t u_end = std::min(offset + consumed, u_start + ubatch_);
  if (boundary == u_end)
    return true;
  // KVarN keeps no plane of an interior boundary (I5-DESIGN.md D-I5-3).
  if (IsKvarn(kv_))
    return false;
  // Every sliding-window ring holds `ring_rows()` rows; rows needed at
  // `boundary` start at `FirstChunkRow` (256-row chunks covering 1024 window
  // rows). They stay intact at `u_end` iff `u_end - first_chunk <= ring_rows`.
  constexpr std::size_t kWin = 1024, kChunk = 256;
  const std::size_t first_chunk =
      boundary <= kWin ? 0 : ((boundary - kWin) / kChunk) * kChunk;
  return u_end - first_chunk <= ring_rows();
}

std::size_t Engine::PrefillCheckpointScratchBytes() const {
  return static_cast<std::size_t>(48) * kConvChannels * 3 * sizeof(float) +
         (has_drafter() ? static_cast<std::size_t>(kEmbd) * sizeof(float) : 0);
}

void Engine::Forward(Session& s, std::span<const std::int32_t> tokens,
                     const LogitsSink& sink, const PrefillYield* yield,
                     std::span<const InputRows> rows,
                     std::span<const std::size_t> checkpoints,
                     const PrefillCheckpointConsumer& on_checkpoint) {
  std::unique_lock<std::mutex> lock(mutex_);
  if (s.pos_ + tokens.size() > capacities_.context)
    throw std::runtime_error("inkling2: context exhausted");
  for (auto t : tokens)
    if (t < 0 || static_cast<std::uint32_t>(t) >= weights_.config.n_vocab_text)
      throw std::runtime_error("inkling2: token id out of range");
  if (!checkpoints.empty()) {
    if (!on_checkpoint || checkpoints.size() > kMaxPassCheckpoints)
      throw std::invalid_argument("inkling2: invalid in-pass checkpoints");
    const std::size_t start_pos = s.pos_;
    for (std::size_t i = 0; i < checkpoints.size(); ++i) {
      if ((i > 0 && checkpoints[i] <= checkpoints[i - 1]) ||
          !CanCaptureInPass(start_pos, tokens.size(), checkpoints[i]))
        throw std::invalid_argument("inkling2: unsupported in-pass boundary");
    }
  }
  Impl::YieldRun run;
  Impl::YieldRun* yr = nullptr;
  if (yield != nullptr &&
      ((yield->groups >= 2 && yield->yield) || yield->cancelled)) {
    const std::size_t ubatches = (tokens.size() + ubatch_ - 1) / ubatch_;
    run.spec = yield;
    run.lock = &lock;
    run.total = ubatches * 48;
    yr = &run;
  }
  for (const auto& r : rows)
    if (r.device == nullptr || r.first + r.count > tokens.size())
      throw std::runtime_error("inkling2: input rows outside the batch");
  struct RowsScope {  // the yield callback may run other sessions: rows belong
                      // to this call only
    Impl* i;
    std::span<const InputRows> saved;
    std::vector<Impl::UbatchCheckpoint>* saved_cps;
    ~RowsScope() {
      i->input_rows = saved;
      i->ubatch_cps = saved_cps;
    }
  } rows_scope{impl_.get(), impl_->input_rows, impl_->ubatch_cps};
  impl_->input_rows = rows;
  // A yielded pass may resume after another thread attaches adapters or a
  // drafter.
  const auto programs = impl_->prefill;
  Impl::PrefillInputs inputs{
      s.lora_words_, programs->drafter ? impl_->AcquireFeatures() : nullptr};
  std::ranges::copy(s.term_layout_, inputs.layout.begin());
  std::size_t done = 0;
  std::size_t next_cp = 0;
  while (done < tokens.size()) {
    const std::size_t n = std::min<std::size_t>(ubatch_, tokens.size() - done);
    const std::size_t u_start = s.pos_;
    const std::size_t u_end = u_start + n;
    std::vector<Impl::UbatchCheckpoint> u_cps;
    std::size_t n_interior = 0;
    while (next_cp < checkpoints.size() && checkpoints[next_cp] <= u_end) {
      const std::size_t pos = checkpoints[next_cp];
      Impl::UbatchCheckpoint item{};
      item.index = next_cp;
      item.position = pos;
      item.local_t = static_cast<int>(pos - u_start);
      u_cps.push_back(std::move(item));
      if (pos < u_end)
        ++n_interior;
      ++next_cp;
    }
    struct CpDevScope {  // the interior checkpoints' device state
      Impl* impl = nullptr;
      bool shared = false;  // impl's preallocated state, else owned below
      float* conv = nullptr;
      float* draft_f = nullptr;
      ~CpDevScope() {
        if (shared) {
          impl->cp_busy = false;
        } else if (conv != nullptr || draft_f != nullptr) {
          const std::shared_lock<std::shared_mutex> gate(CaptureGate());
          if (conv != nullptr)
            (void)hipFree(conv);
          if (draft_f != nullptr)
            (void)hipFree(draft_f);
        }
      }
    } cp_dev{.impl = impl_.get()};
    constexpr std::size_t kConvFloats = Impl::kCpConvFloats;
    if (n_interior > 0) {
      float* conv = impl_->cp_conv;
      float* draft_f = programs->drafter ? impl_->cp_draft_f : nullptr;
      if (impl_->cp_busy) {  // a prefill inside another's yield
        const std::shared_lock<std::shared_mutex> gate(CaptureGate());
        Check(hipMalloc(reinterpret_cast<void**>(&cp_dev.conv),
                        n_interior * kConvFloats * sizeof(float)),
              "cp conv alloc");
        if (programs->drafter)
          Check(hipMalloc(reinterpret_cast<void**>(&cp_dev.draft_f),
                          n_interior * kEmbd * sizeof(float)),
                "cp draft_f alloc");
        conv = cp_dev.conv;
        draft_f = cp_dev.draft_f;
      } else {
        impl_->cp_busy = true;
        cp_dev.shared = true;
      }
      std::size_t slot = 0;
      for (auto& cp : u_cps) {
        if (cp.position < u_end) {
          cp.conv = conv + slot * kConvFloats;
          if (draft_f != nullptr)
            cp.draft_f = draft_f + slot * kEmbd;
          ++slot;
        }
      }
    }
    if (s.hooks_ != nullptr)
      s.hooks_->BeforeWrite(s.pos_, s.pos_ + n);
    s.BackRows(s.pos_, s.pos_ + n, true);
    // Record drafter first position after gap-restart check for this ubatch.
    const std::size_t draft_first =
        programs->drafter
            ? ((u_start > s.draft_.valid || u_start < s.draft_.first)
                   ? u_start
                   : s.draft_.first)
            : 0;
    impl_->ubatch_cps = u_cps.empty() ? nullptr : &u_cps;
    impl_->Ubatch(*programs, inputs, s, tokens.subspan(done, n),
                  static_cast<int>(done), done + n == tokens.size(), sink, yr);
    impl_->ubatch_cps = nullptr;
    done += n;
    if (!u_cps.empty()) {
      Check(hipStreamSynchronize(impl_->s), "checkpoint sync");
      for (const auto& cp : u_cps) {
        PrefillCheckpoint pub{};
        pub.position = cp.position;
        pub.valid_end = u_end;
        pub.conv = cp.conv;
        pub.logits = cp.logits;
        pub.draft_f = cp.draft_f;
        if (programs->drafter) {
          pub.draft_first = draft_first;
          pub.draft_valid = cp.position;
          pub.draft_f_pos = cp.position - 1;
        }
        on_checkpoint(cp.index, pub);
      }
    }
    if (yr != nullptr && done < tokens.size())
      impl_->MaybeYield(yr, false);  // between ubatches
  }
  Check(hipStreamSynchronize(impl_->s), "forward sync");
}

}  // namespace gufo::models::inkling2
