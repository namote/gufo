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

#include "src/core/adapt/lora_device.hpp"
#include "src/core/hip/host_allocations.hpp"
#include "src/ext/session_state_hip.hpp"
#include "src/models/inkling2/adaptation.hpp"
#include "src/models/inkling2/dspark_layout.hpp"
#include "src/models/inkling2/hip/fast.hpp"
#include "src/models/inkling2/hip/fast_bf16.hpp"
#include "src/models/inkling2/hip/fast_plan.hpp"
#include "src/models/inkling2/hip/kernels.hpp"
#include "src/models/inkling2/hip/kvarn.hpp"
#include "src/models/inkling2/hip/prefill_bf16.hpp"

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

struct In {
  const float* p;
  int ld;
};

}  // namespace

struct Engine::Impl {
  Engine* eng = nullptr;
  const Inkling2Config* cfg = nullptr;
  const Inkling2Weights* w = nullptr;
  hipStream_t s = nullptr;
  // Prefill side stream for projections that run beside larger ones.
  hipStream_t ps = nullptr;
  hipEvent_t ev_fork = nullptr, ev_join = nullptr, ev_bank = nullptr;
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
  bool pf_open = false;
  void Prefetch(const fs::TouchList& l) {
    if (!decode_prefetch || l.n == 0)
      return;
    Check(hipEventRecord(ev_pf, ds), "prefetch fork");
    Check(hipStreamWaitEvent(dps, ev_pf, 0), "prefetch fork");
    fs::TouchN(dps, l, kPrefetchBlocks);
    pf_open = true;
  }
  void PrefetchJoin() {
    if (!pf_open)
      return;
    Check(hipEventRecord(ev_pfj, dps), "prefetch join");
    Check(hipStreamWaitEvent(ds, ev_pfj, 0), "prefetch join");
    pf_open = false;
  }
  hipEvent_t ev_msg[2] = {};
  // DSpark drafter (Engine::AttachDrafter) and the target features it reads:
  // the inputs of visit slots 5, 29 and 47 and the final normed output, [row]
  // [4][2304] (decode steps: d_feat; prefill ubatches: p_feat).
  std::unique_ptr<Drafter> dsp;
  float* d_feat = nullptr;
  float* p_feat = nullptr;
  static int FeatureIndex(int slot_idx) {
    return slot_idx == 5 ? 0 : slot_idx == 29 ? 1 : slot_idx == 47 ? 2 : -1;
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
  struct LayerFast {
    bool proj = false;   // q, gate, rel, k, v are Q8_0 with K = 2304
    bool oproj = false;  // attn_output Q8_0, K = 3072
    bool tiny = false;   // sink / conv projections are F32 / F16 / BF16
    int moe =
        -1;  // fast MoE format (fs::kFmtQ8 / kFmtNvfp4) or -1 (generic kernels)
    bool bproj = false;     // q, gate, rel, k, v BF16 (GemvBf16)
    bool btiny = false;     // with bproj: sink / conv taps BF16, same launch
    bool boproj = false;    // attn_output BF16
    bool bmoe = false;      // experts BF16 or MXFP8 (MoeGemvBf16)
    bool bmx = false;       // with bmoe: MXFP8 (E4M3 + UE8M0 exponents)
    void* bt = nullptr;     // f16 [1024][16] relative bias table
    bool tiny_pad = false;  // F32 copies (padded to 64 rows) of sink / conv
                            // projections exist
    float *sink_f = nullptr, *kconv_f = nullptr, *vconv_f = nullptr;
  };
  std::array<LayerFast, 24> lf{};
  bool head_fast = false;
  bool head_bf16 = false;  // BF16 LM head (GemvBf16 with the softcap)
  bool batch_ok = false;   // fs::DecodePlan::batch_capable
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
  // delta before softcap. Plain rows keep the model's fused routes.
  std::unique_ptr<const LoraDevice> lora;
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
  struct LoraPassRows {
    std::uint32_t end_row = 0;
    const Session* session = nullptr;
  };
  using LoraPass = std::span<const LoraPassRows>;
  /// The decode or verification step's sessions; empty when none adapts.
  std::array<LoraPassRows, kernels::rocm::adapt::kMaxSpans> dpass{};
  std::size_t dpass_n = 0;
  [[nodiscard]] LoraPass DPass() const { return {dpass.data(), dpass_n}; }
  /// The sessions of the running proposal batch (Engine::ProposeBatch).
  std::array<const Session*, dsp::kHeadSessions> draft_sessions{};

  [[nodiscard]] int LoraM(adapt::MatrixRole role, int ip) const {
    if (!lora)
      return -1;
    return lora->Matrix(
        role, ip < 0 ? adapt::kGlobalLayer : static_cast<std::uint32_t>(ip));
  }
  /// `ss`'s words for adapted matrix `m`, or null when it does not adapt it.
  static const LoraWord* LoraWords(const Session* ss, int m) {
    if (ss == nullptr || m < 0 || !ss->lora_words_ ||
        static_cast<std::size_t>(m) >= ss->lora_mask_.size() ||
        !ss->lora_mask_[static_cast<std::size_t>(m)])
      return nullptr;
    return static_cast<const LoraWord*>(ss->lora_words_.get()) +
           static_cast<std::size_t>(m) * adapt::kMaxSessionLoras;
  }
  [[nodiscard]] bool LoraAdapts(LoraPass pass, adapt::MatrixRole role,
                                int ip) const {
    const int m = LoraM(role, ip);
    return std::ranges::any_of(pass, [&](const LoraPassRows& r) {
      return LoraWords(r.session, m) != nullptr;
    });
  }
  struct Projection {
    adapt::MatrixRole role;
    const float* x;
    float* y;
    int ldy;
  };

  /// Consecutive projections with the same input share their decode shrink.
  /// The text head projects only the visible prefix of the stored vocabulary.
  template<std::size_t N>
  void LoraAfter(hipStream_t st, float* t, LoraPass pass, int ip, int ldx,
                 int rows, const Projection (&outputs)[N]) {
    if (!lora || rows <= 0)
      return;
    std::array<kernels::rocm::adapt::LoraDecodeProjection, N> projections;
    for (std::size_t begin = 0; begin < N;) {
      const float* x = outputs[begin].x;
      std::size_t count = 0;
      do {
        const auto& output = outputs[begin++];
        const int m = LoraM(output.role, ip);
        if (m < 0)
          continue;
        std::array<LoraSpan, kernels::rocm::adapt::kMaxSpans> spans;
        bool active = false;
        for (std::size_t i = 0; i < pass.size(); ++i) {
          spans[i] = {pass[i].end_row, LoraWords(pass[i].session, m)};
          active = active || spans[i].words;
        }
        if (active) {
          const auto stride = static_cast<std::uint32_t>(output.ldy);
          const adapt::LoraColumns col{
              output.y, stride, std::min(stride, lora->Out(m)), nullptr, 0};
          projections[count++] =
              LoraDevice::Projection(std::span(spans.data(), pass.size()), col);
        }
      } while (begin < N && outputs[begin].x == x);
      std::string error;
      if (count && !lora->ApplyGroup(
                       st, t, {x, nullptr}, static_cast<std::uint32_t>(ldx),
                       static_cast<std::uint32_t>(rows),
                       std::span(projections.data(), count), {}, &error))
        throw std::invalid_argument(error);
    }
  }
  /// One session's `n` tokens of an adapted expert layer through the
  /// unfused kernels (BF16 / MXFP8: the grouped BF16 GEMV; other formats:
  /// MoeGemm), the deltas on the per-pair gate|up and down rows (words null:
  /// that matrix unadapted), combined with the routing weights into out
  /// [n][2304]. x [n][2304], ids and wts [n][8].
  void LoraExperts(hipStream_t st, float* t, const LayerWeights& L,
                   const LayerFast& F, const float* x, const int* ids,
                   const float* wts, int n, float* out, const LoraWord* wgu,
                   const LoraWord* wd) {
    const int E = static_cast<int>(cfg->n_expert);
    const int K = static_cast<int>(cfg->n_expert_used);
    const int nff = static_cast<int>(cfg->n_ff_expert);
    if (K > 8)
      throw std::runtime_error("inkling2: LoRA experts need <= 8 per token");
    const float* gscale =
        L.ffn_gate_up_scale ? DF(L.ffn_gate_up_scale) : nullptr;
    const float* dscale = L.ffn_down_scale ? DF(L.ffn_down_scale) : nullptr;
    for (int c0 = 0; c0 < n; c0 += kLoraExpertRows) {
      const int cn = std::min(kLoraExpertRows, n - c0);
      const int P = cn * K;
      const float* xs = x + static_cast<std::size_t>(c0) * kEmbd;
      const int* is = ids + static_cast<std::size_t>(c0) * K;
      const float* ws = wts + static_cast<std::size_t>(c0) * K;
      const fs::Bf16MoeGroups bg{lgroups.sorted, lgroups.ue, lgroups.ub,
                                 lgroups.un, lgroups.nd};
      const int slots = std::min(E, P);
      if (F.bmoe) {
        fs::MoeRouteGroup(st, is, P, lgroups);
        fs::MoeGemvBf16(st, D(L.ffn_gate_up_exps), 2 * nff, kEmbd, gscale, xs,
                        kEmbd, K, bg, slots, lgu, 2 * nff,
                        F.bmx ? D(L.ffn_gate_up_mx) : nullptr);
      } else {
        fs::RouteBuild(st, is, P, E, loff, lsorted);
        kk::MoeGemm(st, static_cast<int>(L.ffn_gate_up_exps.type),
                    D(L.ffn_gate_up_exps), 2 * nff, kEmbd, E, gscale, xs, kEmbd,
                    K, lsorted, loff, lgu, 2 * nff, P);
      }
      if (wgu != nullptr) {
        const LoraSpan span{static_cast<std::uint32_t>(P), wgu};
        lora->Apply(st, t, std::span(&span, 1), xs, kEmbd, lgu, 2 * nff,
                    static_cast<std::uint32_t>(2 * nff),
                    static_cast<std::uint32_t>(P),
                    LoraRows{is, static_cast<std::uint32_t>(K)});
      }
      kk::Situ(st, lgu, lact, nff, P, cfg->situ_beta, cfg->situ_linear_beta);
      if (F.bmoe)
        fs::MoeGemvBf16(st, D(L.ffn_down_exps), kEmbd, nff, dscale, lact, nff,
                        0, bg, slots, lye, kEmbd,
                        F.bmx ? D(L.ffn_down_mx) : nullptr);
      else
        kk::MoeGemm(st, static_cast<int>(L.ffn_down_exps.type),
                    D(L.ffn_down_exps), kEmbd, nff, E, dscale, lact, nff, 0,
                    lsorted, loff, lye, kEmbd, P);
      if (wd != nullptr) {
        const LoraSpan span{static_cast<std::uint32_t>(P), wd};
        lora->Apply(st, t, std::span(&span, 1), lact, nff, lye, kEmbd, kEmbd,
                    static_cast<std::uint32_t>(P), LoraRows{is, 1});
      }
      kk::MoeCombine(st, lye, ws, out + static_cast<std::size_t>(c0) * kEmbd,
                     kEmbd, cn, K);
    }
  }
  /// Dispatch each decode row once, coalescing the contiguous plain rows.
  /// Adapted rows of one session share its matrix words.
  template<class Run>
  void ForLoraRows(int first_matrix, int second_matrix, Run run) {
    int plain = 0, begin = 0;
    if (first_matrix >= 0 || second_matrix >= 0) {
      for (const auto& span : DPass()) {
        const int end = static_cast<int>(span.end_row);
        const auto* first = LoraWords(span.session, first_matrix);
        const auto* second = LoraWords(span.session, second_matrix);
        if (end > begin && (first || second)) {
          if (begin > plain)
            run(plain, begin - plain, nullptr, nullptr);
          run(begin, end - begin, first, second);
          plain = end;
        }
        begin = end;
      }
    }
    if (nb > plain)
      run(plain, nb - plain, nullptr, nullptr);
  }
  /// Allocates the delta scratches and, when some adapter adapts experts,
  /// the adapted-expert buffers.
  void InitLora() {
    lt_s = NewBuf(lora->ScratchFloats());
    lt_ds = NewBuf(lora->ScratchFloats());
    bool experts = false;
    for (std::uint32_t il = 0; il < cfg->n_phys; ++il)
      experts = experts ||
                lora->Matrix(adapt::MatrixRole::kExpertGateUp, il) >= 0 ||
                lora->Matrix(adapt::MatrixRole::kExpertDown, il) >= 0;
    if (!experts)
      return;
    const auto pairs = static_cast<std::size_t>(kLoraExpertRows) * 8;
    const auto ff = static_cast<std::size_t>(cfg->n_ff_expert);
    lgu = NewBuf(pairs * 2 * ff);
    lact = NewBuf(pairs * ff);
    lye = NewBuf(pairs * kEmbd);
    lmoe = NewBuf(static_cast<std::size_t>(U) * kEmbd);
    loff = NewInts(129);
    lsorted = NewInts(pairs);
    lgroups.sorted = NewInts(pairs);
    lgroups.ue = NewInts(128);
    lgroups.ub = NewInts(128);
    lgroups.un = NewInts(128);
    lgroups.nd = NewInts(1);
    lgroups.qx = NewRaw(pairs * fs::kMoeQuantBytes);
  }
  /// The DSpark proposal head reads the target head's rows: each proposing
  /// session's head delta applies to them (Drafter::SetHeadDelta).
  void ShareDraftHeadLora() {
    if (!dsp || !lora || LoraM(adapt::MatrixRole::kOutputHead, -1) < 0)
      return;
    dsp->SetHeadDelta([this](hipStream_t st, std::size_t g, const float* x,
                             float* y, int rows, int cols,
                             const std::int32_t* map) {
      const LoraWord* words = LoraWords(
          draft_sessions[g], LoraM(adapt::MatrixRole::kOutputHead, -1));
      if (words == nullptr)
        return;
      const LoraSpan span{static_cast<std::uint32_t>(rows), words};
      lora->Apply(st, lt_ds, std::span(&span, 1), x, kEmbd, y,
                  static_cast<std::size_t>(cols),
                  static_cast<std::uint32_t>(cols),
                  static_cast<std::uint32_t>(rows), LoraRows{}, map);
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
  // rows a weight GEMV or attention launch takes; wider steps run as
  // consecutive launches of at most this many rows (same per-row arithmetic)
  static constexpr int kChunk = 8;
  // steps of at least this many rows run the dense Q8 GEMVs through int8
  // WMMA (same outputs; slower for fewer rows, whose tiles are half empty)
  static constexpr int kMmaRows = kChunk + 1;
  // The LM head and the three-input (global-layer) projections take the int8
  // WMMA path from a full chunk: at 8 rows the head's per-row GEMV runs 4 to 7
  // waves per SIMD and streams about 150 GB/s, WMMA about 195 GB/s (the
  // one-input projections and the output matrix stay faster per row)
  static constexpr int kMmaHeadRows = kChunk;
  // verification steps from this many rows group the MoE pairs by expert
  // (consecutive rows of a session share most of their experts; several
  // sessions' rows share fewer)
  static constexpr int kGroupedVerifyRows = 4;
  static constexpr int kGroupedBatchVerifyRows = 6;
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
  struct Visit {
    int ip;    // physical layer
    bool msg;  // a later pass's core visit (loop controllers on its inputs)
  };
  std::vector<Visit> d_visits;  // the decode step's visits (BuildDecode)
  int d_visit = 0;              // index of the visit DLayer builds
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
    for (hipEvent_t e :
         {ev_bank, ev_msg[0], ev_msg[1], ev_visit[0], ev_visit[1]})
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
  }

  static bool IsType(const TensorRef& t, int ty) {
    return static_cast<int>(t.type) == ty;
  }
  static bool SmallType(const TensorRef& t) {
    const int ty = static_cast<int>(t.type);
    return ty == kk::kTF32 || ty == kk::kTF16 || ty == kk::kTBF16;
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
    for (hipEvent_t* e :
         {&ev_bank, &ev_msg[0], &ev_msg[1], &ev_visit[0], &ev_visit[1]})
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
    // attention split workspaces: one launch's rows (kChunk)
    d_ws_o = NewBuf(kChunk * kMaxSplit * 8 * 12 * 128);
    d_ws_m = NewBuf(kChunk * kMaxSplit * 8 * 12);
    d_ws_l = NewBuf(kChunk * kMaxSplit * 8 * 12);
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
      f.proj = lp.proj;
      f.oproj = lp.oproj;
      f.tiny = lp.tiny;
      f.moe = lp.moe;
      f.bproj = lp.bproj;
      f.btiny = lp.btiny;
      f.boproj = lp.boproj;
      f.bmoe = lp.bmoe;
      f.bmx = lp.bmx;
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
    head_fast = plan.head_fast;
    head_bf16 = plan.head_bf16;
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

  /// kk::Gemm, or for a BF16 matrix the exact BF16 kernel (the same bits,
  /// its weights read once per 256 tokens instead of once per 8).
  void Gemm(hipStream_t st, const TensorRef& wt, const float* x, int ldx,
            float* out, int ldo, int n_tokens, int rows) {
    const int k = static_cast<int>(wt.ne[0]);
    if (IsType(wt, kk::kTBF16) && fs::Bf16SupportedK(k) && ldx % 4 == 0 &&
        reinterpret_cast<std::uintptr_t>(x) % 16 == 0) {
      fs::Bf16Gemv g{};
      g.k = k;
      g.x = x;
      g.ldx = ldx;
      g.nb = n_tokens;
      g.m[g.n++] = {.w = D(wt), .rows = rows, .in = 0, .y = out, .ys = ldo};
      fs::GemvBf16(st, g);
      return;
    }
    kk::Gemm(st, static_cast<int>(wt.type), D(wt), rows, k, x, ldx, out, ldo,
             n_tokens);
  }
  void G(const TensorRef& wt, const float* x, int ldx, float* out, int ldo,
         int n_tokens, int rows = 0) {
    Gemm(s, wt, x, ldx, out, ldo, n_tokens,
         rows ? rows : static_cast<int>(wt.ne[1]));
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

  /// Sink and (global layers) dynamic conv-tap projections from the padded
  /// F32 copies.
  void SkinnyProj(hipStream_t st, const LayerWeights& L, const LayerFast& F,
                  bool is_swa, const float* iq, const float* ik,
                  const float* iv) {
    (void)L;
    fs::SkinnyPrefill(st, iq, kEmbd, F.sink_f, 24, Sb, 24, T);
    if (!is_swa) {
      fs::SkinnyPrefill(st, ik, kEmbd, F.kconv_f, 32, dynK, 32, T);
      fs::SkinnyPrefill(st, iv, kEmbd, F.vconv_f, 32, dynV, 32, T);
    }
  }

  // ---- one layer visit ----
  /// `side`: work for the side stream, enqueued beside the MoE gate/up GEMM.
  void Layer(Session& ss, int ip, int slot_idx,
             const float* msg /*[T][4][2304] or null*/,
             const std::function<void()>& side = {}) {
    const LayerWeights& L = w->layers[ip];
    const LayerFast& F = lf[ip];
    const bool is_swa = !L.is_global;
    Session::Slot& slot = ss.slots_[slot_idx];
    // The session's LoRA: its adapted k/v need the F32 window inputs and an
    // adapted output projection the F32 attention output, which the fused
    // routes leave in F16 only.
    const LoraPassRows lora_rows[1] = {{~0U, &ss}};
    const LoraPass lp(lora_rows);
    using R = adapt::MatrixRole;
    const bool lora_kv = is_swa && (LoraAdapts(lp, R::kAttnK, ip) ||
                                    LoraAdapts(lp, R::kAttnV, ip));
    const bool lora_o = LoraAdapts(lp, R::kAttnOut, ip);
    if (dsp && FeatureIndex(slot_idx) >= 0)
      CaptureFeature(s, cur, T, FeatureIndex(slot_idx), p_feat);
    // The producers of the projection inputs also write their F16 copies.
    void* const in16[3] = {p_iq16, p_ik16, p_iv16};
    bool have16 = false;

    // A. attention inputs
    In inp[3] = {{cur, kEmbd}, {cur, kEmbd}, {cur, kEmbd}};
    bool normed =
        false;  // the fused mix already wrote the normalised inputs into in[]
    if (L.attn_res_query) {
      const int nq = is_swa ? 1 : 3;
      if (!msg) {
        fs::MixJob mj{};
        kk::MixStates st = States(cur);
        for (int i = 0; i < st.n; ++i)
          mj.st[mj.n++] = st.ptr[i];
        mj.query = DF(L.attn_res_query);
        mj.nq = nq;
        mj.ntok = T;
        for (int j = 0; j < nq; ++j) {
          mj.outq[j] = in[j];
          mj.outh[j] = F.proj ? in16[j] : nullptr;
          mj.nw[j] = is_swa ? DF(L.attn_norm)
                            : DF(j == 0   ? L.attn_q_inp_norm
                                 : j == 1 ? L.attn_k_inp_norm
                                          : L.attn_v_inp_norm);
        }
        fs::Mix(s, mj, cfg->rms_eps);
        normed = true;
        have16 = F.proj;
      } else {
        // The controllers that follow read the mixes' inverse RMS (summed as
        // their gate prologue would) instead of re-reading the rows.
        FMix(States(cur), DF(L.attn_res_query), nq, mixed,
             msg ? xinv : nullptr);
        for (int j = 0; j < 3; ++j)
          inp[j] = {mixed + (is_swa ? 0 : j) * kEmbd, nq * kEmbd};
      }
    }
    if (msg) {
      fs::CtlPJobs cj{};
      cj.n = 3;
      for (int j = 0; j < 3; ++j) {
        const LoopController& c = L.loop[kStreamQ + j];
        cj.j[j] = {
            inp[j].p,
            inp[j].ld,
            msg + j * kEmbd,
            4 * kEmbd,
            HW(c.down),
            HW(c.gain),
            HW(c.forget),
            gate64 + static_cast<std::size_t>(j) * U * 64,
            ctl[j],
            msg_inv ? msg_inv + static_cast<std::size_t>(j) * T : nullptr,
            xinv + static_cast<std::size_t>(is_swa ? 0 : j) * T,
            ctl_half ? 1 : 0};
      }
      // The input norms run inside the controllers' apply (same values).
      if (ctl_half && F.proj && T >= kFusedCtlNormTokens && !lora_kv) {
        for (int j = 0; j < 3; ++j) {
          cj.j[j].nw = DF(is_swa   ? L.attn_norm
                          : j == 0 ? L.attn_q_inp_norm
                          : j == 1 ? L.attn_k_inp_norm
                                   : L.attn_v_inp_norm);
          // Only the sink projection reads an F32 window-layer input (q's).
          cj.j[j].nout = is_swa && j ? nullptr : in[j];
          cj.j[j].nout16 = in16[j];
          const LoopController& c = L.loop[kStreamQ + j];
          cj.j[j].gain4 = HW4(c.gain);
          cj.j[j].forget4 = HW4(c.forget);
        }
        normed = true;
        have16 = true;
      }
      fs::CtlPrefill(s, cj, T, cfg->rms_eps);
      for (int j = 0; j < 3; ++j)
        inp[j] = {ctl[j], kEmbd};
    }
    const float* iq;
    const float* ik;
    const float* iv;
    if (normed && msg) {
      iq = in[0];
      ik = in[1];
      iv = in[2];
    } else if (normed) {
      iq = in[0];
      ik = is_swa ? in[0] : in[1];
      iv = is_swa ? in[0] : in[2];
    } else if (is_swa) {
      const float* nw = DF(L.attn_norm);
      if (msg) {
        // Only the sink projection reads an F32 window-layer input (q's).
        for (int j = 0; j < 3; ++j)
          kk::RmsNorm(s, inp[j].p, inp[j].ld, nw,
                      F.proj && j && !lora_kv ? nullptr : in[j], kEmbd, kEmbd,
                      T, cfg->rms_eps, F.proj ? in16[j] : nullptr);
        have16 = F.proj;
        iq = in[0];
        ik = in[1];
        iv = in[2];
      } else {
        kk::RmsNorm(s, inp[0].p, inp[0].ld, nw, in[0], kEmbd, kEmbd, T,
                    cfg->rms_eps, F.proj ? in16[0] : nullptr);
        have16 = F.proj;
        iq = ik = iv = in[0];
      }
    } else {
      kk::RmsNorm(s, inp[0].p, inp[0].ld, DF(L.attn_q_inp_norm), in[0], kEmbd,
                  kEmbd, T, cfg->rms_eps, F.proj ? in16[0] : nullptr);
      kk::RmsNorm(s, inp[1].p, inp[1].ld, DF(L.attn_k_inp_norm), in[1], kEmbd,
                  kEmbd, T, cfg->rms_eps, F.proj ? in16[1] : nullptr);
      kk::RmsNorm(s, inp[2].p, inp[2].ld, DF(L.attn_v_inp_norm), in[2], kEmbd,
                  kEmbd, T, cfg->rms_eps, F.proj ? in16[2] : nullptr);
      have16 = F.proj;
      iq = in[0];
      ik = in[1];
      iv = in[2];
    }

    // B. projections
    const bool fp = F.proj;
    if (fp) {
      const std::size_t n = static_cast<std::size_t>(T) * kEmbd;
      if (!have16) {
        fs::CvtF16(s, iq, p_iq16, n);
        if (ik != iq)
          fs::CvtF16(s, ik, p_ik16, n);
        if (iv != iq && iv != ik)
          fs::CvtF16(s, iv, p_iv16, n);
      }
      const void* a_q = p_iq16;
      const void* a_k = ik != iq ? p_ik16 : p_iq16;
      const void* a_v = iv == iq ? p_iq16 : (iv == ik ? a_k : p_iv16);
      auto mm = [&](hipStream_t st, const TensorRef& wt, const void* a,
                    float* out) {
        fs::GemmDense(st, D(wt), static_cast<int>(wt.ne[1]),
                      static_cast<int>(wt.ne[0]), a, out, DenseItems());
      };
      // q and gate fill the GPU; k, v, rel and the skinny projections have
      // few blocks each and run beside them on the side stream.
      Check(hipEventRecord(ev_fork, s), "fork");
      Check(hipStreamWaitEvent(ps, ev_fork, 0), "fork");
      mm(ps, L.attn_k, a_k, Kb);
      mm(ps, L.attn_v, a_v, Vb);
      mm(ps, L.attn_rel, a_q, Rb);
      if (F.tiny_pad)
        SkinnyProj(ps, L, F, is_swa, iq, ik, iv);
      Check(hipEventRecord(ev_join, ps), "join");
      mm(s, L.attn_q, a_q, Qb);
      mm(s, L.attn_gate, a_q, Gb);
      Check(hipStreamWaitEvent(s, ev_join, 0), "join");
    } else if (F.bproj) {
      // BF16 WMMA on the split inputs, the five matrices in one launch
      // (each reads its input's planes).
      fs::SplitBf16(s, iq, kEmbd, T, kEmbd, pf_terms, p_bpl);
      const void* pk = p_bpl;
      if (ik != iq) {
        fs::SplitBf16(s, ik, kEmbd, T, kEmbd, pf_terms, p_bpl_k);
        pk = p_bpl_k;
      }
      const void* pv = iv == iq ? p_bpl : pk;
      if (iv != iq && iv != ik) {
        fs::SplitBf16(s, iv, kEmbd, T, kEmbd, pf_terms, p_bpl_v);
        pv = p_bpl_v;
      }
      const fs::Bf16WmmaMat mats[] = {{D(L.attn_q), kQ, p_bpl, Qb, kQ},
                                      {D(L.attn_gate), kQ, p_bpl, Gb, kQ},
                                      {D(L.attn_rel), kRel, p_bpl, Rb, kRel},
                                      {D(L.attn_k), kKV, pk, Kb, kKV},
                                      {D(L.attn_v), kKV, pv, Vb, kKV}};
      fs::GemmBf16WmmaMulti(s, mats, 5, kEmbd, pf_terms, T);
    } else {
      G(L.attn_q, iq, kEmbd, Qb, kQ, T);
      G(L.attn_k, ik, kEmbd, Kb, kKV, T);
      G(L.attn_v, iv, kEmbd, Vb, kKV, T);
      G(L.attn_rel, iq, kEmbd, Rb, kRel, T);
      G(L.attn_gate, iq, kEmbd, Gb, kQ, T);
    }
    LoraAfter(s, lt_s, lp, ip, kEmbd, T,
              {{R::kAttnQ, iq, Qb, kQ},
               {R::kAttnGate, iq, Gb, kQ},
               {R::kAttnK, ik, Kb, kKV},
               {R::kAttnV, iv, Vb, kKV}});
    const float* dk = is_swa ? nullptr : dynK;
    const float* dv = is_swa ? nullptr : dynV;
    if (F.tiny_pad) {
      if (!fp)
        SkinnyProj(s, L, F, is_swa, iq, ik, iv);
    } else {
      G(L.attn_sink_proj, iq, kEmbd, Sb, 24, T);
      if (!is_swa) {
        G(L.attn_k_conv_proj, ik, kEmbd, dynK, 32, T);
        G(L.attn_v_conv_proj, iv, kEmbd, dynV, 32, T);
        dk = dynK;
        dv = dynV;
      }
    }
    const float conv_scale =
        1.0f / std::sqrt(static_cast<float>((is_swa ? 1 : 2) * 4 + 1));
    float* cs = slot.conv;

    // C/D. clips, KV write, attention
    {
      fs::PrefillAttn pa{};
      pa.n = T;
      pa.pos0 = pos0;
      pa.cap = static_cast<int>(slot.rows);
      pa.swa = is_swa ? 1 : 0;
      // The K/V short convolutions run inside the cache write; the histories
      // advance after it.
      pa.kraw = Kb;
      pa.vraw = Vb;
      pa.kst = cs + kConvOffK * 3;
      pa.vst = cs + kConvOffV * 3;
      pa.kw = DF(L.attn_k_conv);
      pa.vw = DF(L.attn_v_conv);
      pa.kdyn = dk;
      pa.vdyn = dv;
      pa.conv_scale = conv_scale;
      pa.q = Qb;
      pa.r = Rb;
      pa.qscale = DF(L.attn_q_clip);
      pa.rclip = DF(L.attn_rel_clip);
      pa.kc = slot.k;
      pa.vc = slot.v;
      pa.qn = p_qn16;
      pa.rn = p_rn;
      pa.bt = F.bt;
      pa.sink = Sb;
      pa.gate = Gb;
      pa.out = Ob;
      pa.out16 = F.oproj && !lora_o ? p_ob16 : nullptr;
      pa.qk_thr = cfg->qk_clip;
      pa.r_thr = cfg->rel_clip;
      pa.eps = cfg->rms_eps;
      pa.tau_floor = static_cast<float>(cfg->log_scale_floor);
      pa.tau_alpha = cfg->log_scale_alpha;
      // KVarN (I5-DESIGN.md §3): the chunk attends to its prefix as stored,
      // unpacked to FP16 in the workspace, and to its own rows in FP16; then
      // the groups that end inside it are quantized and the rows the plane
      // keeps stored.
      const bool kvarn_visit = !is_swa && IsKvarn(eng->kv_);
      const auto end = static_cast<unsigned>(pos0 + T);
      if (kvarn_visit) {
        EnsureKvarnWorkspace(end);
        fs::KvarnPack(s, slot.k, slot.v, slot.rec, KvarnWsK(), KvarnWsV(),
                      static_cast<unsigned>(pos0), eng->kvarn_);
        pa.kc = KvarnWsK();
        pa.vc = KvarnWsV();
        pa.cap = static_cast<int>(kvarn_ws_rows);
      }
      fs::AttnPrefill(s, pa);
      if (kvarn_visit) {
        const unsigned first_group =
            std::max(1U, static_cast<unsigned>(pos0) / 128U);
        const unsigned end_group = end / 128U;
        for (unsigned g = first_group; g < end_group; g += fs::kKvarnMaxJobs)
          fs::KvarnQuantizeGroups(s, KvarnWsK(), KvarnWsV(), slot.rec, g,
                                  std::min(fs::kKvarnMaxJobs, end_group - g),
                                  eng->kvarn_, kvarn_staging);
        fs::KvarnStoreChunk(s, KvarnWsK(), KvarnWsV(), slot.k, slot.v,
                            static_cast<unsigned>(pos0), end);
      }
      if (ubatch_cps != nullptr) {
        for (const auto& cp : *ubatch_cps) {
          if (cp.conv == nullptr)
            continue;
          float* dst =
              cp.conv + static_cast<std::size_t>(slot_idx) * kConvChannels * 3;
          kk::ConvStateCapture(s, Kb, cs + kConvOffK * 3, dst + kConvOffK * 3,
                               cp.local_t, kKV);
          kk::ConvStateCapture(s, Vb, cs + kConvOffV * 3, dst + kConvOffV * 3,
                               cp.local_t, kKV);
        }
      }
      kk::ConvStateUpdate(s, Kb, cs + kConvOffK * 3, T, kKV);
      kk::ConvStateUpdate(s, Vb, cs + kConvOffV * 3, T, kKV);
    }
    if (F.oproj && !lora_o) {
      fs::GemmDense(s, D(L.attn_output), kEmbd, kQ, p_ob16, AOp, DenseItems());
    } else if (F.boproj) {
      fs::SplitBf16(s, Ob, kQ, T, kQ, pf_terms, p_bpl);
      fs::GemmBf16Wmma(s, D(L.attn_output), kEmbd, kQ, p_bpl, pf_terms, T, AOp,
                       kEmbd);
    } else {
      G(L.attn_output, Ob, kQ, AOp, kEmbd, T);
    }
    LoraAfter(s, lt_s, lp, ip, kQ, T, {{R::kAttnOut, Ob, AOp, kEmbd}});
    // E. residual / block bookkeeping
    if (ubatch_cps != nullptr) {
      for (const auto& cp : *ubatch_cps) {
        if (cp.conv == nullptr)
          continue;
        float* dst =
            cp.conv + static_cast<std::size_t>(slot_idx) * kConvChannels * 3;
        kk::ConvStateCapture(s, AOp, cs + kConvOffAttn * 3,
                             dst + kConvOffAttn * 3, cp.local_t, kEmbd);
      }
    }
    if (ip % cfg->attn_res_block != 0) {
      fs::ConvAdd(s, AOp, cs + kConvOffAttn * 3, DF(L.attn_post_conv), cur, T,
                  kEmbd, 1.0f / std::sqrt(5.0f));
    } else {
      kk::Conv(s, AOp, cs + kConvOffAttn * 3, DF(L.attn_post_conv), nullptr, AO,
               T, kEmbd, 128, 1.0f / std::sqrt(5.0f));
      kk::ConvStateUpdate(s, AOp, cs + kConvOffAttn * 3, T, kEmbd);
      // The partial sum so far becomes a finished block; the next one starts at
      // the attention output. Nothing before this point writes `cur`, so
      // swapping buffers replaces two copies.
      std::swap(cur, blocks[nblocks++]);
      std::swap(cur, AO);
    }
    // ffn_inp = cur
    if (T > kMidVisitCancelTokens)
      CancelPoint(run);

    // F. MoE input
    const float* hin = mixf;
    bool h_done = false;
    if (!msg) {
      fs::MixJob mj{};
      kk::MixStates st = States(cur);
      for (int i = 0; i < st.n; ++i)
        mj.st[mj.n++] = st.ptr[i];
      mj.query = DF(L.ffn_res_query);
      mj.nq = 1;
      mj.ntok = T;
      mj.outq[0] = h;
      mj.outh[0] = F.moe >= 0 ? p_h16 : nullptr;
      mj.nw[0] = DF(L.ffn_norm);
      fs::Mix(s, mj, cfg->rms_eps);
      h_done = true;
    } else {
      FMix(States(cur), DF(L.ffn_res_query), 1, mixf, msg ? xinv : nullptr);
    }
    if (msg) {
      const LoopController& c = L.loop[kStreamFfn];
      fs::CtlPJobs cj{};
      cj.n = 1;
      cj.j[0] = {mixf,
                 kEmbd,
                 msg + 3 * kEmbd,
                 4 * kEmbd,
                 HW(c.down),
                 HW(c.gain),
                 HW(c.forget),
                 gate64,
                 ctl[0],
                 msg_inv ? msg_inv + 3 * static_cast<std::size_t>(T) : nullptr,
                 xinv,
                 ctl_half ? 1 : 0};
      if (ctl_half && F.moe >= 0 && T >= kFusedCtlNormTokens) {
        cj.j[0].nw = DF(L.ffn_norm);
        cj.j[0].nout = h;
        cj.j[0].nout16 = p_h16;
        cj.j[0].gain4 = HW4(c.gain);
        cj.j[0].forget4 = HW4(c.forget);
        h_done = true;
      }
      fs::CtlPrefill(s, cj, T, cfg->rms_eps);
      hin = ctl[0];
    }
    if (!h_done)
      kk::RmsNorm(s, hin, kEmbd, DF(L.ffn_norm), h, kEmbd, kEmbd, T,
                  cfg->rms_eps, F.moe >= 0 ? p_h16 : nullptr);

    // G. MoE
    const float* moe_rows = moe;
    if (Moe(L, lf[ip], side, lp, ip, &moe_rows)) {
      if (ubatch_cps != nullptr) {
        for (const auto& cp : *ubatch_cps) {
          if (cp.conv == nullptr)
            continue;
          float* dst =
              cp.conv + static_cast<std::size_t>(slot_idx) * kConvChannels * 3;
          fs::MoeTailStateCapture(s, ye, cs + kConvOffFfn * 3,
                                  dst + kConvOffFfn * 3, cp.local_t, kEmbd);
        }
      }
      fs::MoeTail(s, ye, cs + kConvOffFfn * 3, DF(L.ffn_post_conv), cur, T,
                  kEmbd, 1.0f / std::sqrt(5.0f));
    } else {
      if (ubatch_cps != nullptr) {
        for (const auto& cp : *ubatch_cps) {
          if (cp.conv == nullptr)
            continue;
          float* dst =
              cp.conv + static_cast<std::size_t>(slot_idx) * kConvChannels * 3;
          kk::ConvStateCapture(s, moe_rows, cs + kConvOffFfn * 3,
                               dst + kConvOffFfn * 3, cp.local_t, kEmbd);
        }
      }
      kk::Conv(s, moe_rows, cs + kConvOffFfn * 3, DF(L.ffn_post_conv), nullptr,
               AO, T, kEmbd, 128, 1.0f / std::sqrt(5.0f));
      kk::ConvStateUpdate(s, moe_rows, cs + kConvOffFfn * 3, T, kEmbd);
      kk::Add(s, cur, AO, cur, T * kEmbd);
    }
  }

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

  /// The routed experts of the ubatch. True: the fast kernels left the per-slot
  /// rows in `ye` (the caller fuses their sum into the tail, MoeTail); false:
  /// the sum is in `moe`.
  /// The ubatch's experts: true with the per-pair rows in `ye` (MoeTail),
  /// false with the combined rows in *rows (`moe`; lmoe for an adapted
  /// session, LoraExperts).
  bool Moe(const LayerWeights& L, const LayerFast& F,
           const std::function<void()>& side, LoraPass lp, int ip,
           const float** rows) {
    const int E = static_cast<int>(cfg->n_expert),
              K = static_cast<int>(cfg->n_expert_used);
    const int nff = static_cast<int>(cfg->n_ff_expert);
    fs::RouterPrefill(s, HW(L.ffn_gate_inp), h, rlog, T, ctl_half);
    if (K == 8 && E == 128)
      fs::TopkPrefill(s, rlog, DF(L.exp_probs_b), ids_d, wts, T,
                      cfg->expert_weights_scale);
    else
      kk::RouterTopK(s, rlog, DF(L.exp_probs_b), ids_d, wts, T, E, K,
                     cfg->expert_weights_scale);
    const int P = T * K;
    {
      const int mgu = LoraM(adapt::MatrixRole::kExpertGateUp, ip);
      const int md = LoraM(adapt::MatrixRole::kExpertDown, ip);
      const LoraWord* wgu = LoraWords(lp.front().session, mgu);
      const LoraWord* wd = LoraWords(lp.front().session, md);
      if (wgu != nullptr || wd != nullptr) {
        if (side)
          side();
        LoraExperts(s, lt_s, L, F, h, ids_d, wts, T, lmoe, wgu, wd);
        *rows = lmoe;
        return false;
      }
    }
    if (F.moe >= 0) {
      const int tile = T >= 512 ? 128 : 32;
      const int max_items = (P + tile - 1) / tile + E;
      fs::MoeRoute(s, ids_d, wts, P, tile, mws);  // h's F16 copy is in p_h16
      if (side)
        side();
      fs::MoeGuPrefill(s, F.moe, tile, D(L.ffn_gate_up_exps),
                       L.ffn_gate_up_scale ? DF(L.ffn_gate_up_scale) : nullptr,
                       p_h16, p_act16, mws, max_items, cfg->situ_beta,
                       cfg->situ_linear_beta, nff);
      // per-(token, slot) outputs go to `ye`, then are summed in slot order (no
      // f32 atomics: two identical prefills must give identical bits, which the
      // cache and seeded sampling rely on)
      fs::MoeDownPrefill(s, F.moe, tile, D(L.ffn_down_exps),
                         L.ffn_down_scale ? DF(L.ffn_down_scale) : nullptr,
                         p_act16, ye, mws, max_items, kEmbd);
      return true;
    }
    if (F.bmoe) {
      if (K != 8 || E > 128)  // the act planes and MoeRoute's 128 experts
        throw std::runtime_error("inkling2: WMMA experts need 8 of <= 128");
      // BF16 / MXFP8 experts through BF16 WMMA on the split inputs (the
      // dense planes are free again), per-pair rows into `ye` as above.
      const int tile = T >= 512 ? 128 : 32;
      const int max_items = (P + tile - 1) / tile + E;
      fs::MoeRoute(s, ids_d, wts, P, tile, mws);
      fs::SplitBf16(s, h, kEmbd, T, kEmbd, pf_terms, p_bpl);
      if (side)
        side();
      fs::MoeGuBf16Wmma(s, D(L.ffn_gate_up_exps),
                        F.bmx ? D(L.ffn_gate_up_mx) : nullptr,
                        L.ffn_gate_up_scale ? DF(L.ffn_gate_up_scale) : nullptr,
                        p_bpl, T, pf_terms, mws, max_items, tile, p_apl, U * K,
                        cfg->situ_beta, cfg->situ_linear_beta);
      fs::MoeDownBf16Wmma(s, D(L.ffn_down_exps),
                          F.bmx ? D(L.ffn_down_mx) : nullptr,
                          L.ffn_down_scale ? DF(L.ffn_down_scale) : nullptr,
                          p_apl, U * K, pf_terms, mws, max_items, tile, ye);
      return true;
    }
    // The side work (the next layer's messages) runs on every route.
    if (side)
      side();
    fs::RouteBuild(s, ids_d, P, E, off_d, sorted_d);
    kk::MoeGemm(s, static_cast<int>(L.ffn_gate_up_exps.type),
                D(L.ffn_gate_up_exps), 2 * nff, kEmbd, E,
                L.ffn_gate_up_scale ? DF(L.ffn_gate_up_scale) : nullptr, h,
                kEmbd, K, sorted_d, off_d, gu, 2 * nff, P);
    kk::Situ(s, gu, act, nff, P, cfg->situ_beta, cfg->situ_linear_beta);
    kk::MoeGemm(s, static_cast<int>(L.ffn_down_exps.type), D(L.ffn_down_exps),
                kEmbd, nff, E,
                L.ffn_down_scale ? DF(L.ffn_down_scale) : nullptr, act, nff, 0,
                sorted_d, off_d, ye, kEmbd, P);
    kk::MoeCombine(s, ye, wts, moe, kEmbd, T, K);
    return false;
  }

  // =============================================================================================
  // Decode (T = 1): the whole 48-visit step as one HIP graph per
  // attention-split bucket. All position / token / session state is read from
  // device memory (d_step, d_tbl).
  // =============================================================================================
  const float* DS(const TensorRef& t) const {
    return static_cast<const float*>(dw.Ptr(t));
  }

  void GenericG(const TensorRef& wt, const float* x, float* out, int rows = 0) {
    const int n = rows ? rows : static_cast<int>(wt.ne[1]);
    Gemm(ds, wt, x, static_cast<int>(wt.ne[0]), out, n, 1, n);
  }

  // the post-conv + residual of the last op is deferred so that the next mix
  // can absorb it
  struct Pending {
    bool on = false;
    fs::ConvResidArgs a{};
  } pend;
  void FlushPending() {
    if (!pend.on)
      return;
    fs::ConvResid(ds, pend.a, nb);
    pend.on = false;
  }

  void DMix(const float* last, const float* query, int nq, float* out,
            const float* const* nw = nullptr, int ostride = 0) {
    fs::MixJob mj{};
    mj.ntok = nb;
    mj.ostride = ostride;
    for (int i = 0; i < d_ns; ++i)
      mj.st[mj.n++] = d_states[i];
    mj.st[mj.n++] = last;
    mj.query = query;
    mj.out = out;
    mj.nq = nq;
    if (nw)
      for (int q = 0; q < nq; ++q)
        mj.nw[q] = nw[q];
    if (pend.on) {
      if (nq == 1) {
        mj.has_cr = 1;
        mj.cr = pend.a;
        pend.on = false;
      } else {
        FlushPending();
      }
    }
    fs::Mix(ds, mj, cfg->rms_eps);
  }

  float* NewBlock() {
    if (nblk_alloc >= 16)
      throw std::runtime_error("inkling2: too many blocks");
    return d_blk[nblk_alloc++];
  }

  void DLayer(int ip, int slot_idx, const float* msg, int bucket_ctx) {
    const LayerWeights& L = w->layers[ip];
    const LayerFast& F = lf[ip];
    const bool swa = !L.is_global;
    float* cur = d_cur;
    const fs::SlotEntry* slot = d_tbl + slot_idx;
    const int* pos = d_step + decode_rows;

    // The visit before this one read q (and the controllers) beside its
    // expert input; the first one reads q now.
    const int vi = d_visit++;
    if (F.proj || F.bproj) {
      fs::TouchList tl;
      tl.Add(vi == 0 ? D(L.attn_q) : D(L.attn_gate),
             vi == 0 ? L.attn_q.size_bytes : L.attn_gate.size_bytes);
      Prefetch(tl);
    }
    // A. attention inputs
    const float* inp[3] = {cur, cur, cur};
    const bool three = msg || !swa;  // separate q / k / v inputs
    bool normed =
        false;  // the mix already wrote the normalised inputs into d_in
    if (L.attn_res_query) {
      const int nq = swa ? 1 : 3;
      if (!msg) {
        const float* nwp[3];
        for (int j = 0; j < 3; ++j)
          nwp[j] = swa ? DS(L.attn_norm)
                       : DS(j == 0   ? L.attn_q_inp_norm
                            : j == 1 ? L.attn_k_inp_norm
                                     : L.attn_v_inp_norm);
        DMix(cur, DS(L.attn_res_query), nq, d_in, nwp, kSIn);
        normed = true;
      } else {
        DMix(cur, DS(L.attn_res_query), nq, d_mixed, nullptr, kSIn);
        for (int j = 0; j < 3; ++j)
          inp[j] = d_mixed + (swa ? 0 : j) * kEmbd;
      }
    } else {
      FlushPending();
    }
    // The input of this visit, now that the mix applied the previous visit's
    // deferred residual.
    if (dsp && FeatureIndex(slot_idx) >= 0)
      CaptureFeature(ds, cur, nb, FeatureIndex(slot_idx), d_feat);
    fs::CtlJobs cj{};
    if (msg) {
      cj.n = 3;
      for (int j = 0; j < 3; ++j) {
        const LoopController& c = L.loop[kStreamQ + j];
        cj.x[j] = inp[j];
        cj.msg[j] = msg + j * kEmbd;
        cj.down[j] = HW(c.down);
        cj.gain[j] = ctl_half ? HW4(c.gain) : HW(c.gain);
        cj.forget[j] = ctl_half ? HW4(c.forget) : HW(c.forget);
        cj.half = ctl_half;
        cj.g64[j] = d_g64 + j * 64;
        cj.out[j] = d_ctl + j * kEmbd;
        cj.xs[j] = kSIn;
        cj.ms[j] = kSCtl * static_cast<int>(cfg->CoreLen());  // all core layers
        cj.gs[j] = 4 * 64;
        cj.os[j] = kSCtl;
        inp[j] = cj.out[j];
      }
      fs::CtlGate(ds, cj, cfg->rms_eps, nb);
    }
    if (!normed) {
      fs::NormJobs nj{};
      nj.n = three ? 3 : 1;
      for (int j = 0; j < nj.n; ++j) {
        nj.x[j] = inp[j];
        nj.out[j] = d_in + j * kEmbd;
        nj.xs[j] = msg ? kSCtl : kEmbd;
        nj.os[j] = kSIn;
        nj.w[j] = swa ? DS(L.attn_norm)
                      : DS(j == 0   ? L.attn_q_inp_norm
                           : j == 1 ? L.attn_k_inp_norm
                                    : L.attn_v_inp_norm);
      }
      if (msg)  // the controllers' outputs, normed in the same launch
        fs::CtlApplyRms(ds, cj, nj, d_ccnt, cfg->rms_eps, nb);
      else
        fs::Rms(ds, nj, cfg->rms_eps, nb);
    }
    const float* iq = d_in;
    const float* ik = three ? d_in + kEmbd : d_in;
    const float* iv = three ? d_in + 2 * kEmbd : d_in;

    // B. projections: Q [3072] | gate [3072] | rel [384] | K [1024] | V [1024]
    float* Qb = d_proj;
    float* Gb = d_proj + 3072;
    float* Rb = d_proj + 6144;
    float* Kb = d_proj + 6528;
    float* Vb = d_proj + 7552;
    const bool fuse_tiny =
        F.tiny && (F.proj || F.btiny);  // sink / dynamic-tap rows ride in the
                                        // projection launch
    if (F.proj) {
      fs::ProjSpec ps{};
      const TensorRef* ws[5] = {&L.attn_q, &L.attn_gate, &L.attn_rel, &L.attn_k,
                                &L.attn_v};
      const int in_idx[5] = {0, 0, 0, three ? 1 : 0, three ? 2 : 0};
      ps.n = 5;
      for (int i = 0; i < 5; ++i) {
        ps.w[i] = D(*ws[i]);
        ps.m[i] = static_cast<int>(ws[i]->ne[1]);
        ps.in[i] = in_idx[i];
      }
      if (fuse_tiny) {
        auto add = [&](const TensorRef& t, int in, float* y, int rows, int ys) {
          ps.tw[ps.tn] = D(t);
          ps.ttype[ps.tn] = static_cast<int>(t.type);
          ps.trows[ps.tn] = rows;
          ps.tin[ps.tn] = in;
          ps.ty[ps.tn] = y;
          ps.tys[ps.tn] = ys;
          ++ps.tn;
        };
        add(L.attn_sink_proj, 0, d_sink, 24, 24);
        if (!swa) {
          add(L.attn_k_conv_proj, three ? 1 : 0, d_dyn, 32, 64);
          add(L.attn_v_conv_proj, three ? 2 : 0, d_dyn + 32, 32, 64);
        }
      }
      const int ni = three ? 3 : 1;
      if (nb >= (three ? kChunk : kMmaRows)) {
        // one weight read for all rows, int8 WMMA
        fs::QuantRows(ds, kEmbd, d_in, ni, kSIn, nb, d_qa, d_qs);
        if (!fs::ProjMma(ds, ps, d_qa, d_qs, ni, d_proj, nb, kSIn, kSProj,
                         d_in))
          throw std::runtime_error("inkling2: projection layout");
      } else
        for (int c0 = 0; c0 < nb; c0 += kChunk) {
          fs::ProjSpec pc = ps;
          for (int i = 0; i < pc.tn; ++i)
            pc.ty[i] += static_cast<std::size_t>(c0) * pc.tys[i];
          fs::ProjMulti(ds, pc, d_in + static_cast<std::size_t>(c0) * kSIn,
                        three ? 3 : 1,
                        d_proj + static_cast<std::size_t>(c0) * kSProj,
                        std::min(kChunk, nb - c0), kSIn, kSProj);
        }
    } else if (F.bproj) {
      // One exact BF16 launch over the five matrices (and the sink and
      // conv-tap rows), every row of the step; d_proj, d_sink and d_dyn as
      // the Q8_0 launches lay them out.
      fs::Bf16Gemv g{};
      g.k = kEmbd;
      g.x = d_in;
      g.ldx = kSIn;
      g.nb = nb;
      const TensorRef* ws[5] = {&L.attn_q, &L.attn_gate, &L.attn_rel, &L.attn_k,
                                &L.attn_v};
      float* ys[5] = {Qb, Gb, Rb, Kb, Vb};
      const int in_idx[5] = {0, 0, 0, three ? 1 : 0, three ? 2 : 0};
      for (int i = 0; i < 5; ++i)
        g.m[g.n++] = {.w = D(*ws[i]),
                      .rows = static_cast<int>(ws[i]->ne[1]),
                      .in = in_idx[i],
                      .y = ys[i],
                      .ys = kSProj};
      if (fuse_tiny) {
        g.m[g.n++] = {.w = D(L.attn_sink_proj),
                      .rows = 24,
                      .in = 0,
                      .y = d_sink,
                      .ys = 24};
        if (!swa) {
          g.m[g.n++] = {.w = D(L.attn_k_conv_proj),
                        .rows = 32,
                        .in = three ? 1 : 0,
                        .y = d_dyn,
                        .ys = 64};
          g.m[g.n++] = {.w = D(L.attn_v_conv_proj),
                        .rows = 32,
                        .in = three ? 2 : 0,
                        .y = d_dyn + 32,
                        .ys = 64};
        }
      }
      fs::GemvBf16(ds, g);
    } else {
      GenericG(L.attn_q, iq, Qb);
      GenericG(L.attn_gate, iq, Gb);
      GenericG(L.attn_rel, iq, Rb);
      GenericG(L.attn_k, ik, Kb);
      GenericG(L.attn_v, iv, Vb);
    }
    if (dpass_n != 0) {
      using R = adapt::MatrixRole;
      LoraAfter(ds, lt_ds, DPass(), ip, kSIn, nb,
                {{R::kAttnQ, iq, Qb, kSProj},
                 {R::kAttnGate, iq, Gb, kSProj},
                 {R::kAttnK, ik, Kb, kSProj},
                 {R::kAttnV, iv, Vb, kSProj}});
    }
    float* dynK = d_dyn;
    float* dynV = d_dyn + 32;
    if (fuse_tiny) {
      // computed inside the projection launch
    } else if (F.tiny) {
      fs::TinyJobs tj{};
      tj.n = 0;
      auto add = [&](const TensorRef& t, const float* x, float* y, int rows) {
        tj.w[tj.n] = D(t);
        tj.type[tj.n] = static_cast<int>(t.type);
        tj.x[tj.n] = x;
        tj.y[tj.n] = y;
        tj.rows[tj.n] = rows;
        tj.xs[tj.n] = kSIn;
        tj.ys[tj.n] = (y == d_sink) ? 24 : 64;
        ++tj.n;
      };
      add(L.attn_sink_proj, iq, d_sink, 24);
      if (!swa) {
        add(L.attn_k_conv_proj, ik, dynK, 32);
        add(L.attn_v_conv_proj, iv, dynV, 32);
      }
      fs::Tiny(ds, tj, nb);
    } else {
      GenericG(L.attn_sink_proj, iq, d_sink);
      if (!swa) {
        GenericG(L.attn_k_conv_proj, ik, dynK);
        GenericG(L.attn_v_conv_proj, iv, dynV);
      }
    }

    if ((F.oproj || F.boproj) &&
        (swa || bucket_ctx < 8192)) {  // the output projection and
                                       // the router, read during the
                                       // attention (skip on deep
                                       // global visits where KV
                                       // traffic saturates DRAM and
                                       // evicts MALL)
      fs::TouchList tl;
      tl.Add(D(L.attn_output), L.attn_output.size_bytes);
      if (ctl_half)
        tl.Add(HW(L.ffn_gate_inp), L.ffn_gate_inp.size_bytes / 2);
      Prefetch(tl);
    }
    // C. conv + clip + KV write (in the attention launch for distinct
    // sessions' rows)
    fs::KvPrepArgs ka{};
    {
      ka.k = Kb;
      ka.v = Vb;
      ka.dk = swa ? nullptr : dynK;
      ka.dv = swa ? nullptr : dynV;
      ka.wk = DS(L.attn_k_conv);
      ka.wv = DS(L.attn_v_conv);
      ka.slot = slot;
      ka.conv_off_k = kConvOffK;
      ka.conv_off_v = kConvOffV;
      ka.pos = pos;
      ka.scale = 1.0f / std::sqrt(static_cast<float>((swa ? 1 : 2) * 4 + 1));
      ka.qk_thr = cfg->qk_clip;
      ka.eps = cfg->rms_eps;
      ka.ld = kSProj;
      ka.ldd = 64;
      ka.cap = VCap(slot_idx);
      ka.ri = VRows();
      if (verify_mode)
        fs::KvPrep(ds, ka, nb);
    }

    // D. attention + gate
    {
      fs::AttnArgs aa{};
      aa.slot = slot;
      aa.pos = pos;
      aa.q = Qb;
      aa.r = Rb;
      aa.qscale = DS(L.attn_q_clip);
      aa.rclip = DS(L.attn_rel_clip);
      aa.bt = F.bt;
      aa.sink = d_sink;
      aa.gate = Gb;
      aa.out = d_ob;
      aa.ws_o = d_ws_o;
      aa.ws_m = d_ws_m;
      aa.ws_l = d_ws_l;
      aa.swa = swa ? 1 : 0;
      if (swa) {
        aa.chunk = 128;
        aa.nsplit = 8;
      } else {
        int chunk = std::clamp(bucket_ctx / 32, 128, 2048);
        chunk = std::max(chunk, (bucket_ctx / 256 + 63) / 64 * 64);
        aa.chunk = chunk;
        aa.nsplit = (bucket_ctx + chunk - 1) / chunk;
      }
      aa.qk_thr = cfg->qk_clip;
      aa.r_thr = cfg->rel_clip;
      aa.tau_floor = static_cast<float>(cfg->log_scale_floor);
      aa.tau_alpha = cfg->log_scale_alpha;
      aa.ldp = kSProj;
      aa.ws_tok = static_cast<int>(kMaxSplit * 8 * 12);
      if (!swa && IsKvarn(eng->kv_)) {
        // KVarN (I5-DESIGN.md §3): the rows go to the plane, a row ending a
        // group quantizes it, then the attention over plane and records.
        if (!verify_mode)
          fs::KvPrep(ds, ka, nb);
        fs::KvarnFlushRows(ds, slot, pos, nb, eng->kvarn_, kvarn_staging);
        for (int c0 = 0; c0 < nb; c0 += kChunk) {
          const int cn = std::min(kChunk, nb - c0);
          const std::size_t o = static_cast<std::size_t>(c0);
          fs::AttnArgs ac = aa;
          ac.slot = aa.slot + o * 48;
          ac.pos = aa.pos + o;
          ac.q = aa.q + o * kSProj;
          ac.r = aa.r + o * kSProj;
          ac.gate = aa.gate + o * kSProj;
          ac.sink = aa.sink + o * 24;
          ac.out = aa.out + o * kQ;
          fs::KvarnAttnDecode(ds, ac, eng->kvarn_, cn);
        }
      } else if (!verify_mode) {
        fs::KvAttnDecode(ds, ka, aa, nb);
      } else {
        for (int c0 = 0; c0 < nb; c0 += kChunk) {
          const int cn = std::min(kChunk, nb - c0);
          const std::size_t o = static_cast<std::size_t>(c0);
          fs::AttnArgs ac = aa;
          ac.slot = aa.slot + o * 48;
          ac.pos = aa.pos + o;
          ac.q = aa.q + o * kSProj;
          ac.r = aa.r + o * kSProj;
          ac.gate = aa.gate + o * kSProj;
          ac.sink = aa.sink + o * 24;
          ac.out = aa.out + o * kQ;
          if (verify_one_session && !swa && cn > 1)
            fs::AttnDecodeRows(ds, ac, cn);
          else
            fs::AttnDecode(ds, ac, cn);
        }
      }
    }
    if (F.oproj)
      if (nb >= kMmaRows) {
        fs::QuantRows(ds, kQ, d_ob, 1, kQ, nb, d_qa, d_qs);
        fs::GemvMma(ds, kQ, D(L.attn_output), d_qa, d_qs, d_ao, kEmbd, 0.f, nb);
      } else
        for (int c0 = 0; c0 < nb; c0 += kChunk)
          fs::GemvQ8(ds, kQ, D(L.attn_output),
                     d_ob + static_cast<std::size_t>(c0) * kQ,
                     d_ao + static_cast<std::size_t>(c0) * kEmbd, kEmbd, 0.f,
                     std::min(kChunk, nb - c0));
    else if (F.boproj) {
      fs::Bf16Gemv g{};
      g.k = kQ;
      g.x = d_ob;
      g.ldx = kQ;
      g.nb = nb;
      g.m[g.n++] = {.w = D(L.attn_output),
                    .rows = kEmbd,
                    .in = 0,
                    .y = d_ao,
                    .ys = kEmbd};
      fs::GemvBf16(ds, g);
    } else
      GenericG(L.attn_output, d_ob, d_ao);
    if (dpass_n != 0)
      LoraAfter(ds, lt_ds, DPass(), ip, kQ, nb,
                {{adapt::MatrixRole::kAttnOut, d_ob, d_ao, kEmbd}});
    {
      fs::ConvResidArgs ca{};
      ca.x = d_ao;
      ca.w = DS(L.attn_post_conv);
      ca.slot = slot;
      ca.conv_off = kConvOffAttn;
      ca.scale = 1.0f / std::sqrt(5.0f);
      ca.cur = cur;
      ca.blk = nullptr;
      ca.cap = VCap(slot_idx);
      ca.ri = VRows();
      if (ip % static_cast<int>(cfg->attn_res_block) == 0) {
        ca.blk = NewBlock();
        d_states[d_ns++] = ca.blk;
      }
      pend.on = true;
      pend.a = ca;
    }

    // The next visit's q projection and attention-input controllers, read
    // while this visit's expert input and router run.
    if (vi + 1 < static_cast<int>(d_visits.size()) &&
        (lf[d_visits[vi + 1].ip].proj || lf[d_visits[vi + 1].ip].bproj)) {
      const LayerWeights& N = w->layers[d_visits[vi + 1].ip];
      fs::TouchList tl;
      tl.Add(D(N.attn_q), N.attn_q.size_bytes);
      if (ctl_half && d_visits[vi + 1].msg)
        for (int j = 0; j < 3; ++j) {
          const LoopController& c = N.loop[kStreamQ + j];
          tl.Add(HW(c.down), c.down.size_bytes / 2);
          tl.Add(HW4(c.gain), c.gain.size_bytes / 2);
          tl.Add(HW4(c.forget), c.forget.size_bytes / 2);
        }
      Prefetch(tl);
    }
    // F. MoE input
    if (!msg) {
      const float* nwp[1] = {DS(L.ffn_norm)};
      DMix(cur, DS(L.ffn_res_query), 1, d_h, nwp);
    } else {
      DMix(cur, DS(L.ffn_res_query), 1, d_mixf);
      fs::CtlJobs cj{};
      cj.n = 1;
      const LoopController& c = L.loop[kStreamFfn];
      cj.x[0] = d_mixf;
      cj.msg[0] = msg + 3 * kEmbd;
      cj.down[0] = HW(c.down);
      cj.gain[0] = ctl_half ? HW4(c.gain) : HW(c.gain);
      cj.forget[0] = ctl_half ? HW4(c.forget) : HW(c.forget);
      cj.half = ctl_half;
      cj.g64[0] = d_g64;
      cj.out[0] = d_ctl;
      cj.xs[0] = kEmbd;
      cj.ms[0] = kSCtl * static_cast<int>(cfg->CoreLen());
      cj.gs[0] = 4 * 64;
      cj.os[0] = kSCtl;
      fs::CtlGate(ds, cj, cfg->rms_eps, nb);
      fs::NormJobs nj{};
      nj.n = 1;
      nj.x[0] = d_ctl;
      nj.w[0] = DS(L.ffn_norm);
      nj.out[0] = d_h;
      nj.xs[0] = kSCtl;
      nj.os[0] = kEmbd;
      fs::CtlApplyRms(ds, cj, nj, d_ccnt, cfg->rms_eps, nb);
    }

    // G. MoE
    const int E = static_cast<int>(cfg->n_expert);
    fs::Router(ds, HW(L.ffn_gate_inp), DS(L.exp_probs_b), d_h, d_rlog,
               d_counter, d_ids8, d_wts8, cfg->expert_weights_scale, nb,
               ctl_half);
    const int gate_up = LoraM(adapt::MatrixRole::kExpertGateUp, ip);
    const int down = LoraM(adapt::MatrixRole::kExpertDown, ip);
    // The fast expert route leaves eight weighted partials per plain row.
    // When every row is adapted the residual consumes combined rows directly.
    const bool partials =
        F.moe >= 0 &&
        (dpass_n == 0 || std::ranges::any_of(DPass(), [&](const auto& span) {
           return !LoraWords(span.session, gate_up) &&
                  !LoraWords(span.session, down);
         }));
    ForLoraRows(gate_up, down,
                [&](int begin, int n, const LoraWord* wgu, const LoraWord* wd) {
                  DecodeExpertRows(L, F, E, begin, n, wgu, wd, partials);
                });
    {
      fs::ConvResidArgs ca{};
      ca.x = partials ? d_moe_part : d_moe;
      ca.nsum = partials ? 8 : 0;
      ca.w = DS(L.ffn_post_conv);
      ca.slot = slot;
      ca.conv_off = kConvOffFfn;
      ca.scale = 1.0f / std::sqrt(5.0f);
      ca.cur = cur;
      ca.blk = nullptr;
      ca.cap = VCap(slot_idx);
      ca.ri = VRows();
      pend.on = true;
      pend.a = ca;
    }
  }

  void DecodeExpertRows(const LayerWeights& L, const LayerFast& F, int E,
                        int begin, int n, const LoraWord* wgu,
                        const LoraWord* wd, bool partials) {
    const int nff = static_cast<int>(cfg->n_ff_expert);
    const auto offset = static_cast<std::size_t>(begin);
    const float* x = d_h + offset * kEmbd;
    const int* ids = d_ids8 + offset * 8;
    const float* wts = d_wts8 + offset * 8;
    float* out = d_moe + offset * kEmbd;
    float* part = d_moe_part + offset * 8 * kEmbd;
    if (wgu || wd) {
      LoraExperts(ds, lt_ds, L, F, x, ids, wts, n, out, wgu, wd);
      if (partials) {
        // The common residual tail sums eight partials. Supply the
        // combined adapted row in the first partial and zero the others.
        Check(hipMemsetAsync(part, 0,
                             std::size_t(n) * 8 * kEmbd * sizeof(float), ds),
              "expert partials");
        Check(hipMemcpy2DAsync(part, 8 * kEmbd * sizeof(float), out,
                               kEmbd * sizeof(float), kEmbd * sizeof(float),
                               std::size_t(n), hipMemcpyDeviceToDevice, ds),
              "expert partials");
      }
      return;
    }
    // Choose the plain row's arithmetic with the full step width. Only the
    // input and output extents of that kernel shrink to the plain run.
    if (F.moe >= 0 &&
        (nb >= kChunk ||
         (verify_mode &&
          nb >= (verify_one_session ? kGroupedVerifyRows
                                    : kGroupedBatchVerifyRows)))) {
      const int slots = std::min(E, 8 * n);
      fs::MoeRouteGroup(ds, ids, 8 * n, d_groups);
      fs::MoeQuantGrouped(ds, F.moe, x, n, kEmbd, d_groups);
      fs::MoeGuGrouped(ds, F.moe, D(L.ffn_gate_up_exps),
                       L.ffn_gate_up_scale ? DS(L.ffn_gate_up_scale) : nullptr,
                       d_groups, slots, d_act8, nff, cfg->situ_beta,
                       cfg->situ_linear_beta);
      fs::MoeQuantGrouped(ds, F.moe, d_act8, 8 * n, nff, d_groups);
      fs::MoeDownGrouped(ds, F.moe, D(L.ffn_down_exps),
                         L.ffn_down_scale ? DS(L.ffn_down_scale) : nullptr,
                         d_groups, slots, wts, part, kEmbd);
    } else if (F.moe >= 0 &&
               fs::MoeGuDown(
                   ds, F.moe, D(L.ffn_gate_up_exps),
                   L.ffn_gate_up_scale ? DS(L.ffn_gate_up_scale) : nullptr,
                   D(L.ffn_down_exps),
                   L.ffn_down_scale ? DS(L.ffn_down_scale) : nullptr, x, ids,
                   wts, d_act8, part, d_moe_cnt, nff, kEmbd, cfg->situ_beta,
                   cfg->situ_linear_beta, n)) {
      // gate/up and down in one launch
    } else if (F.moe >= 0) {
      fs::MoeGu(ds, F.moe, D(L.ffn_gate_up_exps),
                L.ffn_gate_up_scale ? DS(L.ffn_gate_up_scale) : nullptr, x, ids,
                d_act8, nff, cfg->situ_beta, cfg->situ_linear_beta, n);
      fs::MoeDownE(ds, F.moe, D(L.ffn_down_exps),
                   L.ffn_down_scale ? DS(L.ffn_down_scale) : nullptr, d_act8,
                   ids, wts, part, kEmbd, n);
    } else if (F.bmoe) {
      // The generic expert sequence (MoeGemm, Situ, MoeGemm, MoeCombine) for
      // the 8 n pairs of the step, its GEMMs grouped by expert: the same bits
      // as the generic kernels, each used expert's rows read once.
      const int P = 8 * n;
      fs::MoeRouteGroup(ds, ids, P, d_groups);
      const fs::Bf16MoeGroups bg{d_groups.sorted, d_groups.ue, d_groups.ub,
                                 d_groups.un, d_groups.nd};
      const int slots = std::min(E, P);
      fs::MoeGemvBf16(ds, D(L.ffn_gate_up_exps), 2 * nff, kEmbd,
                      L.ffn_gate_up_scale ? DS(L.ffn_gate_up_scale) : nullptr,
                      x, kEmbd, 8, bg, slots, gu, 2 * nff,
                      F.bmx ? D(L.ffn_gate_up_mx) : nullptr);
      kk::Situ(ds, gu, act, nff, P, cfg->situ_beta, cfg->situ_linear_beta);
      fs::MoeGemvBf16(ds, D(L.ffn_down_exps), kEmbd, nff,
                      L.ffn_down_scale ? DS(L.ffn_down_scale) : nullptr, act,
                      nff, 0, bg, slots, ye, kEmbd,
                      F.bmx ? D(L.ffn_down_mx) : nullptr);
      kk::MoeCombine(ds, ye, wts, out, kEmbd, n, 8);
    } else {
      fs::RouteBuild(ds, ids, 8, E, off_d, sorted_d);
      kk::MoeGemm(ds, static_cast<int>(L.ffn_gate_up_exps.type),
                  D(L.ffn_gate_up_exps), 2 * nff, kEmbd, E,
                  L.ffn_gate_up_scale ? DS(L.ffn_gate_up_scale) : nullptr, x,
                  kEmbd, 8, sorted_d, off_d, gu, 2 * nff, 8);
      kk::Situ(ds, gu, act, nff, 8, cfg->situ_beta, cfg->situ_linear_beta);
      kk::MoeGemm(ds, static_cast<int>(L.ffn_down_exps.type),
                  D(L.ffn_down_exps), kEmbd, nff, E,
                  L.ffn_down_scale ? DS(L.ffn_down_scale) : nullptr, act, nff,
                  0, sorted_d, off_d, ye, kEmbd, 8);
      kk::MoeCombine(ds, ye, wts, out, kEmbd, 1, 8);
    }
  }

  /// Enqueues the whole decode step on `ds` (captured or run directly).
  void BuildDecode(int bucket_ctx) {
    float* cur = d_cur;
    pend.on = false;
    // the visits in order (DLayer prefetches the next one's weights)
    d_visits.clear();
    d_visit = 0;
    const int cs = static_cast<int>(cfg->core_start),
              ce = static_cast<int>(cfg->core_end);
    for (int ip = 0; ip < cs; ++ip)
      d_visits.push_back({ip, false});
    for (int pass = 0; pass < static_cast<int>(cfg->n_passes); ++pass)
      for (int ip = cs; ip < ce; ++ip)
        d_visits.push_back({ip, pass > 0});
    for (int ip = ce; ip < static_cast<int>(cfg->n_phys); ++ip)
      d_visits.push_back({ip, false});
    kk::EmbedRows(ds, static_cast<int>(w->token_embd.type), D(w->token_embd),
                  kEmbd, d_step, nb, cur, kEmbd);
    kk::RmsNorm(ds, cur, kEmbd, DS(w->token_embd_norm), cur, kEmbd, kEmbd, nb,
                cfg->rms_eps);
    nblk_alloc = 0;
    d_ns = 0;
    for (int ip = 0; ip < static_cast<int>(cfg->core_start); ++ip)
      DLayer(ip, ip, nullptr, bucket_ctx);
    FlushPending();
    Check(hipMemcpyAsync(d_prelude, cur, nb * kEmbd * 4,
                         hipMemcpyDeviceToDevice, ds),
          "prelude");
    const int prelude_n = d_ns;
    const int core_len = static_cast<int>(cfg->CoreLen());
    const float* bank[16];
    int bank_n = 0;
    for (int pass = 0; pass < static_cast<int>(cfg->n_passes); ++pass) {
      if (pass > 0) {
        FlushPending();
        bank_n = 0;
        for (int i = prelude_n + 1; i < d_ns; ++i)
          bank[bank_n++] = d_states[i];
        Check(hipMemcpyAsync(d_bankout, cur, nb * kEmbd * 4,
                             hipMemcpyDeviceToDevice, ds),
              "bankout");
        Check(hipMemcpyAsync(cur, d_prelude, nb * kEmbd * 4,
                             hipMemcpyDeviceToDevice, ds),
              "restore");
        d_ns = prelude_n;
      }
      for (int ip = static_cast<int>(cfg->core_start);
           ip < static_cast<int>(cfg->core_end); ++ip) {
        if (pass == 0) {
          DLayer(ip, ip, nullptr, bucket_ctx);
        } else {
          if (ip == static_cast<int>(cfg->core_start)) {
            // The messages of every core layer of this pass come from the same
            // bank (the previous pass), so one launch mixes all of them:
            // [token][core layer][4][2304].
            fs::MixJob mj{};
            mj.ntok = nb;
            for (int i = 0; i < bank_n; ++i)
              mj.st[mj.n++] = bank[i];
            mj.st[mj.n++] = d_bankout;
            mj.query = msgq_all;
            mj.out = d_msgs;
            mj.nq = 4 * core_len;
            fs::Mix(ds, mj, cfg->rms_eps);
          }
          const int slot = static_cast<int>(cfg->n_phys) +
                           (pass - 1) * core_len +
                           (ip - static_cast<int>(cfg->core_start));
          DLayer(
              ip, slot,
              d_msgs + static_cast<std::size_t>(ip - cfg->core_start) * kSCtl,
              bucket_ctx);
        }
      }
    }
    for (int ip = static_cast<int>(cfg->core_end);
         ip < static_cast<int>(cfg->n_phys); ++ip)
      DLayer(ip, ip, nullptr, bucket_ctx);
    DMix(cur, DS(w->output_res_query), 1, d_mixf);
    kk::RmsNorm(ds, d_mixf, kEmbd, DS(w->output_norm), d_hn, kEmbd, kEmbd, nb,
                cfg->rms_eps);
    if (dsp)
      CaptureFeature(ds, d_hn, nb, 3, d_feat);
    PrefetchJoin();
    ForLoraRows(LoraM(adapt::MatrixRole::kOutputHead, -1), -1,
                [&](int begin, int n, const LoraWord* words, const LoraWord*) {
                  DecodeHeadRows(begin, n, words);
                });
  }

  void DecodeHeadRows(int begin, int n, const LoraWord* words) {
    const int V = static_cast<int>(cfg->n_vocab_text);
    const float* x = d_hn + static_cast<std::size_t>(begin) * kEmbd;
    float* y = logits_d + static_cast<std::size_t>(begin) * V;
    if (!words && head_fast) {
      // Keep the arithmetic selected by the complete step.
      if (nb >= kMmaHeadRows) {
        fs::QuantRows(ds, kEmbd, x, 1, kEmbd, n, d_qa, d_qs);
        fs::GemvMma(ds, kEmbd, D(w->output), d_qa, d_qs, y, V,
                    cfg->logit_softcap, n);
      } else
        for (int c0 = 0; c0 < n; c0 += kChunk)
          fs::GemvQ8(ds, kEmbd, D(w->output),
                     x + static_cast<std::size_t>(c0) * kEmbd,
                     y + static_cast<std::size_t>(c0) * V, V,
                     cfg->logit_softcap, std::min(kChunk, n - c0));
    } else if (!words && head_bf16) {
      // kk::Gemm + kk::Softcap of every row in one launch (the same bits)
      fs::Bf16Gemv g{};
      g.k = kEmbd;
      g.x = x;
      g.ldx = kEmbd;
      g.nb = n;
      g.softcap = cfg->logit_softcap;
      g.m[g.n++] = {.w = D(w->output), .rows = V, .in = 0, .y = y, .ys = V};
      fs::GemvBf16(ds, g);
    } else {
      Gemm(ds, w->output, x, kEmbd, y, V, n, V);
      if (words) {
        const LoraSpan span{static_cast<std::uint32_t>(n), words};
        lora->Apply(ds, lt_ds, std::span(&span, 1), x, kEmbd, y, V,
                    static_cast<std::uint32_t>(V),
                    static_cast<std::uint32_t>(n));
      }
      kk::Softcap(ds, y, static_cast<std::int64_t>(n) * V, cfg->logit_softcap);
    }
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
      BuildDecode(ctx);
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

  /// The decode or verification step's sessions for the LoRA hooks
  /// (dpass), for the step's lifetime: rows of session g are counts[g]
  /// (null: one each). Left empty when no session adapts anything, so the
  /// step keeps its graph. A step with an adapted session runs eagerly
  /// (temporary: a graph keyed on the sessions' adapted matrices and row
  /// split would keep it; measure before adding one).
  struct LoraStep {
    Impl& impl;
    LoraStep(Impl& i, Session* const* sess, const int* counts, int ng)
        : impl(i) {
      impl.dpass_n = 0;
      if (!impl.lora)
        return;
      bool any = false;
      std::uint32_t end = 0;
      for (int g = 0; g < ng; ++g)
        any = any || sess[g]->lora_words_ != nullptr;
      if (!any)
        return;
      if (ng > static_cast<int>(impl.dpass.size()))
        throw std::runtime_error("inkling2: LoRA step exceeds eight sessions");
      for (int g = 0; g < ng; ++g) {
        end += counts != nullptr ? static_cast<std::uint32_t>(counts[g]) : 1U;
        impl.dpass[static_cast<std::size_t>(g)] = {end, sess[g]};
      }
      impl.dpass_n = static_cast<std::size_t>(ng);
    }
    ~LoraStep() { impl.dpass_n = 0; }
    LoraStep(const LoraStep&) = delete;
    LoraStep& operator=(const LoraStep&) = delete;
  };

  /// One decode step of `n` (<= decode_rows) distinct sessions, one token each,
  /// as one graph launch: the weights are read once for all tokens.
  void DecodeN(Session* const* sess, const std::int32_t* tokens,
               std::vector<float>* const* outs, int n,
               std::int32_t* step_argmax = nullptr,
               const bool* pinned = nullptr,
               std::span<const Engine::LinearSample> linear = {},
               std::int32_t* step_sampled = nullptr) {
    nb = n;
    int maxpos = 0;
    auto* step = step_rows.data();
    for (int b = 0; b < n; ++b) {
      const int pos = static_cast<int>(sess[b]->pos_);
      maxpos = std::max(maxpos, pos);
      step[b] = tokens[b];
      step[decode_rows + b] = pos;
    }
    const int ctx = BucketCtx(maxpos);
    // M2: the cache adapter writes state on the default stream; `ds` is
    // non-blocking, so order it.
    Check(hipStreamSynchronize(s), "pre-decode sync");
    Check(hipMemcpyAsync(d_step, step, (decode_rows + n) * sizeof(*step),
                         hipMemcpyHostToDevice, ds),
          "step");
    for (int b = 0; b < n; ++b)
      Check(hipMemcpyAsync(d_tbl + b * 48, sess[b]->tbl_,
                           48 * sizeof(fs::SlotEntry), hipMemcpyDeviceToDevice,
                           ds),
            "slot table");
    const LoraStep lora_step(*this, sess, nullptr, n);
    const GraphKey key{ctx, n, false, false, decode_prefetch};
    auto it = graphs.end();
    if (dpass_n == 0) {
      it = graphs.find(key);
      if (it == graphs.end() && failed_graphs.count(key) == 0)
        it = CaptureGraph(ctx, key);
    }
    if (it != graphs.end()) {
      Check(hipGraphLaunch(it->second, ds), "graph launch");
    } else {
      BuildDecode(ctx);  // capture was invalidated (see CaptureGraph): run this
                         // step eagerly; a failed key is not retried
    }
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
    if (step_argmax != nullptr) {
      fs::RowsArgmax(ds, logits_d, n, static_cast<int>(V), d_amax_ws, d_amax);
      Check(hipMemcpyAsync(h_amax, d_amax, static_cast<std::size_t>(n) * 4,
                           hipMemcpyDeviceToHost, ds),
            "argmax copy");
    }
    if (!linear.empty() && step_sampled != nullptr)
      LaunchLinearSample(linear, n);
    if (dsp) {
      std::vector<Drafter::Rows> rows(n);
      for (int b = 0; b < n; ++b)
        rows[b] = {.st = &sess[b]->draft_,
                   .feats = d_feat + static_cast<std::size_t>(b) *
                                         Drafter::kFeatureFloats,
                   .pos0 = sess[b]->pos_,
                   .n = 1};
      dsp->InjectRows(ds, rows);
    }
    Check(hipStreamSynchronize(ds), "decode sync");
    if (step_argmax != nullptr)
      std::memcpy(step_argmax, h_amax, static_cast<std::size_t>(n) * 4);
    if (!linear.empty() && step_sampled != nullptr)
      std::memcpy(step_sampled, h_ls_out, static_cast<std::size_t>(n) * 4);
    for (int b = 0; b < n; ++b)
      sess[b]->pos_ += 1;
    nb = 1;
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
    int n = 0;
    auto* step = step_rows.data();
    int maxpos = 0;
    for (int g = 0; g < ng; ++g) {
      const int pos = static_cast<int>(sess[g]->pos_);
      if (BucketCtx(pos + counts[g] - 1) != BucketCtx(pos))
        throw std::runtime_error("inkling2: verification crosses a bucket");
      for (int j = 0; j < counts[g]; ++j, ++n) {
        step[n] = tokens[n];
        step[decode_rows + n] = pos + j;
        step[2 * decode_rows + n] = j;
      }
      maxpos = std::max(maxpos, pos + counts[g] - 1);
    }
    nb = n;
    const int ctx = BucketCtx(maxpos);
    Check(hipStreamSynchronize(s), "pre-verify sync");
    Check(hipMemcpyAsync(d_step, step, (2 * decode_rows + n) * sizeof(*step),
                         hipMemcpyHostToDevice, ds),
          "step");
    for (int g = 0, b = 0; g < ng; ++g)
      for (int j = 0; j < counts[g]; ++j, ++b)
        Check(hipMemcpyAsync(d_tbl + b * 48, sess[g]->tbl_,
                             48 * sizeof(fs::SlotEntry),
                             hipMemcpyDeviceToDevice, ds),
              "slot table");
    verify_mode = true;
    verify_one_session = ng == 1;
    struct Off {
      bool* f;
      bool* one;
      ~Off() {
        *f = false;
        *one = true;
      }
    } off{&verify_mode, &verify_one_session};
    // Several sessions take the per-row attention kernel: their own graphs.
    const GraphKey key{ctx, n, true, ng > 1, decode_prefetch};
    const LoraStep lora_step(*this, sess, counts, ng);
    auto it = vgraphs.end();
    if (dpass_n == 0) {
      it = vgraphs.find(key);
      if (it == vgraphs.end() && failed_graphs.count(key) == 0) {
        it = CaptureGraph(ctx, key);
      }
    }
    if (it != vgraphs.end())
      Check(hipGraphLaunch(it->second, ds), "graph launch");
    else
      BuildDecode(ctx);
    const std::size_t V = cfg->n_vocab_text;
    if (out != nullptr) {
      Check(
          hipMemcpyAsync(h_rows, logits_d, static_cast<std::size_t>(n) * V * 4,
                         hipMemcpyDeviceToHost, ds),
          "logits copy");
      *out = {h_rows, static_cast<std::size_t>(n) * V};
    }
    if (argmax != nullptr) {
      fs::RowsArgmax(ds, logits_d, n, static_cast<int>(V), d_amax_ws, d_amax);
      Check(hipMemcpyAsync(h_amax, d_amax, static_cast<std::size_t>(n) * 4,
                           hipMemcpyDeviceToHost, ds),
            "argmax copy");
    }
    if (!linear.empty() && sampled != nullptr)
      LaunchLinearSample(linear, n);
    Check(hipStreamSynchronize(ds), "verify sync");
    if (argmax != nullptr)
      std::memcpy(argmax, h_amax, static_cast<std::size_t>(n) * 4);
    if (!linear.empty() && sampled != nullptr)
      std::memcpy(sampled, h_ls_out, static_cast<std::size_t>(n) * 4);
    nb = 1;
  }

  /// Keeps the first `keep` rows of the session's verification rows, which
  /// start at step row `row0`.
  /// Keeps the first keep[g] rows of session g's verification rows, which
  /// start at step row row0[g].
  void CommitVerify(Session* const* ss, const int* keep, const int* row0,
                    int ng) {
    std::vector<Drafter::Rows> rows(dsp ? ng : 0);
    for (int g = 0; g < ng; ++g) {
      fs::CommitVerifyConv(ds, static_cast<const fs::SlotEntry*>(ss[g]->tbl_),
                           d_vcap, keep[g], row0[g]);
      if (dsp)
        rows[g] = {.st = &ss[g]->draft_,
                   .feats = d_feat + static_cast<std::size_t>(row0[g]) *
                                         Drafter::kFeatureFloats,
                   .pos0 = ss[g]->pos_,
                   .n = keep[g]};
    }
    if (dsp)
      dsp->InjectRows(ds, rows);
    Check(hipStreamSynchronize(ds), "commit sync");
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

  // ---- one ubatch ----
  void Ubatch(Session& ss, std::span<const std::int32_t> tok, int first_idx,
              bool last_ubatch, const LogitsSink& sink,
              YieldRun* yr = nullptr) {
    T = static_cast<int>(tok.size());
    pos0 = static_cast<int>(ss.pos_);
    run = yr;
    Check(hipMemcpyAsync(tok_d, tok.data(), tok.size() * 4,
                         hipMemcpyHostToDevice, s),
          "token copy");
    kk::EmbedRows(s, static_cast<int>(w->token_embd.type), D(w->token_embd),
                  kEmbd, tok_d, T, cur, kEmbd);
    kk::RmsNorm(s, cur, kEmbd, DF(w->token_embd_norm), cur, kEmbd, kEmbd, T,
                cfg->rms_eps);
    for (const InputRows& r :
         input_rows) {  // image rows replace the (normed) embeddings
      const std::size_t lo = std::max<std::size_t>(r.first, first_idx);
      const std::size_t hi = std::min<std::size_t>(
          r.first + r.count, first_idx + static_cast<std::size_t>(T));
      if (lo >= hi)
        continue;
      Check(hipMemcpyAsync(cur + (lo - first_idx) * kEmbd,
                           r.device + (lo - r.first) * kEmbd,
                           (hi - lo) * kEmbd * sizeof(float),
                           hipMemcpyDeviceToDevice, s),
            "input rows copy");
    }
    nblocks = 0;
    UploadDenseItems();
    int visit = 0;
    for (int ip = 0; ip < static_cast<int>(cfg->core_start); ++ip) {
      Layer(ss, ip, ip, nullptr);
      Tap(visit++, "l_out");
      MaybeYield(yr, true);
    }
    kk::Copy(s, cur, prelude, T * kEmbd);
    const int prelude_n = nblocks;
    const int core_len = static_cast<int>(cfg->CoreLen());
    for (int pass = 0; pass < static_cast<int>(cfg->n_passes); ++pass) {
      int bank_n = 0;
      if (pass > 0) {
        // The previous pass's core blocks and end state become the message bank
        // (buffer swaps).
        for (int i = prelude_n + 1; i < nblocks; ++i)
          std::swap(blocks[i], bank[bank_n++]);
        std::swap(cur, bankout);
        kk::Copy(s, prelude, cur, T * kEmbd);
        nblocks = prelude_n;
      }
      // A layer's messages depend only on the bank: the next layer's are
      // mixed on the side stream while this layer runs (two buffers).
      float* mbuf[2] = {msgs, msgs_next};
      auto launch_msgs = [&](int il) {
        const int b = (il - static_cast<int>(cfg->core_start)) & 1;
        Check(hipEventRecord(ev_bank, s), "msgs");
        Check(hipStreamWaitEvent(ps, ev_bank, 0), "msgs");
        kk::MixStates st{};
        for (int i = 0; i < bank_n; ++i)
          st.ptr[st.n++] = bank[i];
        st.ptr[st.n++] = bankout;
        // Long ubatches also take the messages' inverse RMS from the mix
        // (the controllers' gates then skip that half of their prologue); on
        // short ones the longer side-stream chain would delay the next layer.
        kk::Mix(ps, st, msgq[il], 4, kEmbd, T, mbuf[b], cfg->rms_eps,
                T >= kMsgInvTokens ? minv[b] : nullptr);
        Check(hipEventRecord(ev_msg[b], ps), "msgs");
      };
      if (pass > 0)
        launch_msgs(static_cast<int>(cfg->core_start));
      for (int ip = static_cast<int>(cfg->core_start);
           ip < static_cast<int>(cfg->core_end); ++ip) {
        const int b = (ip - static_cast<int>(cfg->core_start)) & 1;
        const bool more = ip + 1 < static_cast<int>(cfg->core_end);
        if (pass == 0) {
          Layer(ss, ip, ip, nullptr);
        } else {
          Check(hipStreamWaitEvent(s, ev_msg[b], 0), "msgs");
          // The other buffer was read by the previous layer, which is queued
          // on `s` before this point.
          const int slot = static_cast<int>(cfg->n_phys) +
                           (pass - 1) * core_len +
                           (ip - static_cast<int>(cfg->core_start));
          msg_inv = T >= kMsgInvTokens ? minv[b] : nullptr;
          Layer(ss, ip, slot, mbuf[b], [&] {
            if (more)
              launch_msgs(ip + 1);
          });
        }
        Tap(visit++, "l_out");
        // A yield lets other sessions reuse the message buffers.
        if (MaybeYield(yr, true) && pass > 0 && more)
          launch_msgs(ip + 1);
      }
    }
    for (int ip = static_cast<int>(cfg->core_end);
         ip < static_cast<int>(cfg->n_phys); ++ip) {
      Layer(ss, ip, ip, nullptr);
      Tap(visit++, "l_out");
      if (visit < 48)
        MaybeYield(yr,
                   true);  // (the last visit is followed by the head)
    }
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
    if (!last_ubatch && !sink && !dsp && !has_cps)
      return;

    // output: attention-residual mix, norm, lm head, soft cap, crop
    const bool need_all = dsp || sink || has_interior;
    const int out_n = need_all ? T : 1;
    const std::size_t out_off =
        need_all ? 0 : static_cast<std::size_t>(T - 1) * kEmbd;
    {
      kk::MixStates st = States(cur);
      for (int i = 0; i < st.n; ++i)
        st.ptr[i] += out_off;
      kk::Mix(s, st, DF(w->output_res_query), 1, kEmbd, out_n, mixf,
              cfg->rms_eps, nullptr);
    }
    kk::RmsNorm(s, mixf, kEmbd, DF(w->output_norm), hn, kEmbd, kEmbd, out_n,
                cfg->rms_eps);
    if (dsp) {
      CaptureFeature(s, hn, T, 3, p_feat);
      std::vector<Drafter::InjectCapture> dcaps;
      if (has_interior) {
        for (const auto& cp : *ubatch_cps)
          if (cp.draft_f != nullptr)
            dcaps.push_back({cp.local_t - 1, cp.draft_f});
      }
      dsp->Inject(s, ss.draft_, p_feat, static_cast<std::size_t>(pos0), T,
                  dcaps);
      if (!last_ubatch && !sink && !has_cps)
        return;
    }
    const int V = static_cast<int>(cfg->n_vocab_text);
    const LoraPassRows lora_rows[1] = {{~0U, &ss}};
    auto chunk = [&](const float* src_hn, int n, std::vector<float>* host) {
      G(w->output, src_hn, kEmbd, logits_d, V, n, V);
      LoraAfter(s, lt_s, LoraPass(lora_rows), -1, kEmbd, n,
                {{adapt::MatrixRole::kOutputHead, src_hn, logits_d, V}});
      kk::Softcap(s, logits_d, static_cast<std::int64_t>(n) * V,
                  cfg->logit_softcap);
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
        sessions.value_or(kMaxVerifyRows), e->ubatch_);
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
    e->max_context_ = max_context;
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
      layout.rec[i] =
          state.Context({.row_bytes = kKvarnSubRowBytes,
                         .rows = KvarnRegionSubRows(kvarn_, max_context_)});
    } else if (weights_.config.global_layer[phys]) {
      // Global visits keep every position: rows backed as they are written.
      layout.k[i] = state.Context({.row_bytes = kv_row, .rows = max_context_});
      layout.v[i] = state.Context({.row_bytes = kv_row, .rows = max_context_});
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
            state.Context({.row_bytes = kv_row, .rows = max_context_});
        layout.dv[l] =
            state.Context({.row_bytes = kv_row, .rows = max_context_});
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
    sl.rows = sl.global ? max_context_ : ring;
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
      s->draft_.cap[l] = Drafter::WindowLayer(l) ? ring : max_context_;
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
    if (s.pos_ + 1 > max_context_)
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
    if (s.pos_ + 1 > max_context_)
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
  while (n < kMaxVerifyRows && s.pos_ + n < max_context_ &&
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
  if (requested >= dsp::kBlock ||
      (configured_batch_ && capacities_.batch > dsp::kHeadSessions)) {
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
    if (I.p_feat == nullptr)
      I.p_feat =
          I.NewBuf(static_cast<std::size_t>(ubatch_) * Drafter::kFeatureFloats);
    if (I.cp_draft_f == nullptr)
      I.cp_draft_f = I.NewBuf(kMaxPassCheckpoints * kEmbd);
  }
  // the decode graphs gain the feature copies: capture them again
  I.DropGraphs();
  capacities_.draft = requested;
  capacities_.batch =
      std::min<std::size_t>(capacities_.batch, dsp::kHeadSessions);
  I.dsp = std::move(d);
  weight_bytes_ += I.dsp->weight_bytes();
  I.ShareDraftHeadLora();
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
  if (configured_batch_ &&
      capacities_.batch > kernels::rocm::adapt::kMaxSpans) {
    if (error)
      *error = "Inkling LoRA batch exceeds the kernel span capacity";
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
        adapt::MatrixRole::kCount, hipMalloc, weights_.config.n_expert_used);
    if (!device) {
      if (error)
        *error = "inkling2: " + why;
      return false;
    }
    capacities_.batch = std::min<std::size_t>(capacities_.batch,
                                              kernels::rocm::adapt::kMaxSpans);
    I.lora = std::move(device);
    I.InitLora();
    I.ShareDraftHeadLora();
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
    s.lora_mask_.clear();
    s.lora_words_.reset();
    return;
  }
  if (!I.lora)
    throw std::invalid_argument("no LoRA adapter is loaded (--lora)");
  if (s.lora_ && s.lora_words_ && s.lora_->identity == loras->identity)
    return;
  std::vector<bool> mask;
  const auto words = I.lora->Words(*loras, &mask);
  const std::size_t bytes = words.size() * sizeof(LoraWord);
  const std::shared_lock<std::shared_mutex> gate(CaptureGate());
  // Earlier passes may still read the old words.
  Check(hipStreamSynchronize(I.s), "lora words");
  Check(hipStreamSynchronize(I.ds), "lora words");
  if (!s.lora_words_) {
    void* p = nullptr;
    Check(hipMalloc(&p, std::max<std::size_t>(bytes, sizeof(LoraWord))),
          "lora words");
    s.lora_words_ = std::shared_ptr<void>(p, [](void* q) { (void)hipFree(q); });
  }
  Check(hipMemcpy(s.lora_words_.get(), words.data(), bytes,
                  hipMemcpyHostToDevice),
        "lora words");
  s.lora_mask_ = std::move(mask);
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
  if (s.pos_ + 1 > max_context_)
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
  if (s.pos_ + 1 > max_context_)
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
  if (s.pos_ + tokens.size() > max_context_)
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
      float* draft_f = impl_->dsp ? impl_->cp_draft_f : nullptr;
      if (impl_->cp_busy) {  // a prefill inside another's yield
        const std::shared_lock<std::shared_mutex> gate(CaptureGate());
        Check(hipMalloc(reinterpret_cast<void**>(&cp_dev.conv),
                        n_interior * kConvFloats * sizeof(float)),
              "cp conv alloc");
        if (impl_->dsp)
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
        impl_->dsp ? ((u_start > s.draft_.valid || u_start < s.draft_.first)
                          ? u_start
                          : s.draft_.first)
                   : 0;
    impl_->ubatch_cps = u_cps.empty() ? nullptr : &u_cps;
    impl_->Ubatch(s, tokens.subspan(done, n), static_cast<int>(done),
                  done + n == tokens.size(), sink, yr);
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
        if (impl_->dsp) {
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
