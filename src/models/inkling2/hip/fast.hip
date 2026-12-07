#include "src/kernels/rocm/elementwise/pack.hpp"
#include "src/kernels/rocm/elementwise/prefetch.hpp"
#include "src/kernels/rocm/elementwise/rows.hpp"
#include "src/kernels/rocm/gemm/normalized_segments.hpp"
#include "src/kernels/rocm/norm/mapped.hpp"
#include "src/kernels/rocm/recurrent/residual_conv.hpp"
#include "src/kernels/rocm/residual/gated.hpp"
#include "src/kernels/rocm/residual/mix.hpp"
#include "src/kernels/rocm/sampling/argmax.hpp"
#include "src/kernels/rocm/sampling/linear.hpp"
#include "src/kernels/rocm/sampling/softcap.hpp"
// Fast kernels for Inkling 2 Mini. See fast.hpp.
// MIT. Ported from ext/lab (kern.h, kern2.h, attn/attn_kernels.h of this
// repository).
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <stdexcept>
#include <string>
#include <type_traits>

#include "src/kernels/rocm/attention/relative.hpp"
#include "src/kernels/rocm/gemm/row_projection.hpp"
#include "src/kernels/rocm/kv/kvarn_layout.hpp"
#include "src/kernels/rocm/kv/normalized_store.hpp"
#include "src/kernels/rocm/moe/combine.hpp"
#include "src/kernels/rocm/moe/group.hpp"
#include "src/kernels/rocm/moe/half_product.hpp"
#include "src/kernels/rocm/moe/low_bit.hpp"
#include "src/kernels/rocm/moe/route.hpp"
#include "src/kernels/rocm/w8a8/residual_gemv.hpp"
#include "src/models/inkling2/hip/fast.hpp"
#include "src/models/inkling2/hip/fast_plan.hpp"

namespace gufo::models::inkling2::fast {
namespace {
namespace moe = ::gufo::hip::moe;
namespace q8 = ::gufo::hip::w8a8;

// One wave = one row of a tiny matrix (K = 2304, F32 / F16 / BF16) against NB
// un-quantised input vectors.
template<int NB>
__device__ __forceinline__ void tiny_row(const ProjSpec& P,
                                         const float* __restrict__ x, int row,
                                         int lane, int b0, int nvalid,
                                         int ldx) {
  int m = 0;
  while (m < P.tn - 1 && row >= P.trows[m]) {
    row -= P.trows[m];
    ++m;
  }
  if (row >= P.trows[m])
    return;
  const int k = kDecodeHiddenStride;
  const float* xv = x + size_t(P.tin[m]) * k;
  auto project = [&](const auto* base) {
    float acc[NB];
    ::gufo::hip::gemm::RowDots(base + size_t(row) * k, xv, k, ldx, nvalid, acc);
    if (!lane)
      for (int i = 0; i < nvalid; ++i)
        P.ty[m][size_t(b0 + i) * P.tys[m] + row] = acc[i];
  };
  if (P.ttype[m] == 0)
    project(static_cast<const float*>(P.tw[m]));
  else if (P.ttype[m] == 1)
    project(static_cast<const __half*>(P.tw[m]));
  else
    project(static_cast<const hip_bfloat16*>(P.tw[m]));
}

struct OutputTile {
  static constexpr int kProducts = 1;
  unsigned tokens;
  const uint8_t* weights;
  __device__ const uint8_t* Weights(unsigned) const { return weights; }
  __device__ unsigned InputToken(unsigned t) const { return t; }
  int rows, input;
  float* out;
  int stride;
  float softcap;
  __device__ void Store(unsigned t, unsigned r, float v) const {
    out[std::size_t{t} * stride + r] = ::gufo::hip::logits::Softcap(v, softcap);
  }
};

struct ProjectionTiles {
  ProjSpec p;
  unsigned k;
  float* out;
  int ldy;
  float softcap;
  int prefix_tiles;
  unsigned tokens;
  const float* raw = nullptr;
  unsigned raw_stride = 0;

  __device__ OutputTile operator()(unsigned block) const {
    block -= prefix_tiles;
    unsigned first = 0;
    int i = 0;
    while (i + 1 < p.n && block >= (unsigned(p.m[i]) + 15) / 16) {
      block -= (unsigned(p.m[i]) + 15) / 16;
      first += p.m[i++];
    }
    const unsigned row = block * 16;
    const auto* w =
        static_cast<const uint8_t*>(p.w[i]) + std::size_t{row} * (k / 32) * 34;
    return {
        tokens, w,      min(16, p.m[i] - int(row)), p.in[i], out + first + row,
        ldy,    softcap};
  }

  template<int Tokens>
  __device__ bool RunAux(unsigned block, unsigned token, unsigned tokens,
                         const float* x, unsigned stride) const {
    if (block >= unsigned(prefix_tiles))
      return false;
    tiny_row<Tokens>(p, x + std::size_t{token} * stride,
                     block * 8 + threadIdx.x / 32, threadIdx.x % 32, token,
                     min(unsigned(Tokens), tokens - token), stride);
    return true;
  }

  __device__ bool RunTileAux(unsigned block, unsigned token) const {
    return RunAux<16>(block, token, tokens, raw, raw_stride);
  }
  unsigned Count() const {
    unsigned count = 0;
    for (int i = 0; i < p.n; ++i)
      count += (p.m[i] + 15) / 16;
    return count;
  }
};

// ---------------- small ops ----------------
__device__ float CombinedInput(const ConvResidArgs& a, int row, int c) {
  const unsigned slots = max(a.nsum, 1);
  float sum[1];
  moe::CombineRow<1>(a.x + size_t(row) * slots * kDecodeHiddenStride + c,
                     nullptr, slots, kDecodeHiddenStride, sum);
  return sum[0];
}
// post-conv + residual: out = (x + w . history) * scale; block: blk = cur, cur
// = out; else cur += out.
__device__ __forceinline__ void conv_resid_elem(const ConvResidArgs& a, int c,
                                                int tok = 0) {
  const size_t to = (size_t)tok * kDecodeHiddenStride;
  float* st = a.slot[std::size_t(tok) * a.slot_stride].conv +
              (size_t)a.conv_off * 3 + (size_t)c * 3;
  auto input = [&](int lag) { return CombinedInput(a, tok - lag, c); };
  const int lookback = a.cap ? (a.ri ? a.ri[tok] : tok) : 0;
  if (a.cap)
    a.cap[size_t(tok) * kDecodeConvChannels + a.conv_off + c] = input(0);
  const float o = ::gufo::hip::recurrent::ResidualConv4(
      input, st, lookback, a.w + size_t(c) * 4, nullptr, a.cap ? nullptr : st,
      a.scale);
  const float cv = a.cur[to + c];
  if (a.blk) {
    a.blk[to + c] = cv;
    a.cur[to + c] = o;
  } else {
    a.cur[to + c] = cv + o;
  }
}
struct ResidualConv {
  ConvResidArgs args;
  __device__ void Apply(int row, int channel) const {
    conv_resid_elem(args, channel, row);
  }
};
struct FastResidualInputs {
  MixJob job;
  __device__ void Prepare(unsigned row, unsigned width) const {
    if (job.has_cr)
      for (unsigned c = threadIdx.x; c < width; c += blockDim.x)
        conv_resid_elem(job.cr, c, row);
  }
  __device__ const float* Query(unsigned q) const {
    return job.query + size_t(q) * kDecodeHiddenStride;
  }
  __device__ const float* State(unsigned r, unsigned s, unsigned width) const {
    return job.st[s] + size_t(r) * width;
  }
  __device__ ::gufo::hip::residual::MixOutput Destination(
      unsigned r, unsigned q, unsigned width) const {
    const auto base = size_t(r) * width;
    auto* out =
        q < std::size(job.outq) && job.outq[q]
            ? job.outq[q] + base
            : job.out +
                  size_t(r) * (job.ostride ? job.ostride : job.nq * width) +
                  size_t(q) * width;
    auto* half = q < std::size(job.outh) && job.outh[q]
                     ? static_cast<_Float16*>(job.outh[q]) + base
                     : nullptr;
    return {out, half, q < std::size(job.nw) ? job.nw[q] : nullptr, nullptr};
  }
};

struct NormRows {
  NormJobs jobs;
  struct View {
    const float *x, *weight;
    float* out;
    __device__ float Read(unsigned c) const { return x[c]; }
    __device__ void Store(unsigned c, float v) const {
      out[c] = v * (weight ? weight[c] : 1.F);
    }
  };
  __device__ View Row(unsigned job, unsigned token) const {
    return {jobs.x[job] + size_t(token) * jobs.xs[job], jobs.w[job],
            jobs.out[job] + size_t(token) * jobs.os[job]};
  }
};
// y[r] = W[r] . x for a few small matrices (K = 2304). One wave per row.
struct TinyBanks {
  TinyJobs jobs;
  template<unsigned Tokens>
  __device__ void Project(unsigned row, unsigned token, unsigned count,
                          unsigned k) const {
    int i = 0;
    while (row >= unsigned(jobs.rows[i]))
      row -= jobs.rows[i++];
    const auto* x = jobs.x[i] + size_t(token) * jobs.xs[i];
    auto run = [&](const auto* base) {
      float sums[Tokens];
      ::gufo::hip::gemm::RowDots(base + size_t(row) * k, x, k, jobs.xs[i],
                                 count, sums);
      if (threadIdx.x % 32 == 0)
        for (unsigned j = 0; j < count; ++j)
          jobs.y[i][(size_t(token) + j) * jobs.ys[i] + row] = sums[j];
    };
    if (jobs.type[i] == 0)
      run(static_cast<const float*>(jobs.w[i]));
    else if (jobs.type[i] == 1)
      run(static_cast<const __half*>(jobs.w[i]));
    else
      run(static_cast<const hip_bfloat16*>(jobs.w[i]));
  }
};

namespace ia {
constexpr int HD = 128, NH = 24, NKV = 8, RD = 16;
constexpr gufo::hip::kv::ConvCacheShape CacheShape(int slot_stride = 0) {
  return {NKV, HD, slot_stride, kDecodeConvChannels};
}
constexpr gufo::hip::attention::RelativeShape AttentionShape(
    unsigned slot_stride = 0) {
  return {NH, NKV, 1024, slot_stride, 12};
}
}  // namespace ia

void Chk(const char* what) {
  const hipError_t e = hipGetLastError();
  if (e != hipSuccess)
    throw std::runtime_error(std::string("inkling2 fast ") + what + ": " +
                             hipGetErrorString(e));
}

}  // namespace
// ---------------------------------------------------------------------------------------------
namespace {

int TinyBlockCount(const ProjSpec& p) {
  int rows = 0;
  for (int i = 0; i < p.tn; ++i)
    rows += p.trows[i];
  return (rows + 7) / 8;
}

void RawProjection(hipStream_t s, ProjectionTiles tiles, const float* x,
                   unsigned stride, unsigned tokens) {
  if (!tiles.k || tiles.k % 32)
    throw std::invalid_argument("Q8 rows require a multiple of 32 columns");
  tiles.tokens = tokens;
  const unsigned blocks = tiles.Count() + tiles.prefix_tiles;
  if (blocks == 0 || tokens == 0)
    return;
  auto run = [&]<int T>() {
    q8::ResidualGemv<T><<<dim3(blocks, (tokens + T - 1) / T), 256, 0, s>>>(
        tiles, q8::RawResidualInput{x, stride}, tiles.k);
  };
  if (tokens == 1)
    run.template operator()<1>();
  else if (tokens == 2)
    run.template operator()<2>();
  else
    run.template operator()<4>();
  Chk("Q8 residual GEMV");
}

void PackedProjection(hipStream_t s, const ProjectionTiles& tiles,
                      const void* qa, const float* qs, unsigned per,
                      unsigned tokens) {
  if (!tiles.k || tiles.k % 32)
    throw std::invalid_argument("Q8 rows require a multiple of 32 columns");
  const unsigned blocks = tiles.Count() + tiles.prefix_tiles;
  if (blocks == 0 || tokens == 0)
    return;
  const q8::ResidualRows input{static_cast<const q8::Words*>(qa), qs,
                               tiles.k / 16, per};
  q8::SplitQ8Gemm<8><<<dim3(blocks, (tokens + 15) / 16), 256, 0, s>>>(
      tiles, input, tokens, tiles.k);
  Chk("Q8 split GEMM");
}

ProjectionTiles OneMatrix(const void* weights, int rows, unsigned k, float* out,
                          float softcap) {
  ProjSpec p{};
  p.n = 1;
  p.m[0] = rows;
  p.w[0] = weights;
  return {p, k, out, rows, softcap, 0, 0};
}
}  // namespace

void ProjMulti(hipStream_t s, const ProjSpec& p, int k, const float* x,
               float* y, int nb, int ldx, int ldy) {
  RawProjection(s, {p, unsigned(k), y, ldy, 0, TinyBlockCount(p), 0}, x, ldx,
                nb);
}

void GemvQ8(hipStream_t s, int k, const void* w, const float* x, float* y,
            int m, float softcap, int nb) {
  RawProjection(s, OneMatrix(w, m, k, y, softcap), x, k, nb);
}

void Router(hipStream_t s, const void* w, const float* bias, const float* x,
            float* logit_ws, unsigned* counter, int* ids, float* wts,
            float rscale, int nb, int experts, int k, int used, bool half) {
  moe::ProjectSigmoidTopK(half ? moe::WeightType::kBF16 : moe::WeightType::kF32,
                          w, x, logit_ws, bias, ids, wts, nb, experts, k, used,
                          rscale, counter, s);
  Chk("router");
}

namespace {
moe::PackedRows Packed(const MoeWs& ws) {
  return {ws.nitems, ws.item_e, ws.item_start, ws.item_n,
          ws.postok, ws.pair,   ws.posw};
}
void CheckRoute(hipError_t status) {
  if (status != hipSuccess)
    throw std::runtime_error(hipGetErrorString(status));
}
}  // namespace
void MoeGu(hipStream_t s, int fmt, const void* w, const float* escale,
           const float* x, ExpertMap map, float* a, int ff, int k, float beta,
           float lb) {
  moe::ResidualExperts(s, moe::RequireLowBit(fmt), true, w, escale, map, {},
                       nullptr, a, ff, k, x, beta, lb);
  Chk("expert gate/up");
}

void QuantRows(hipStream_t s, int k, const float* x, int per, int ldt, int nb,
               void* qa, float* qs) {
  if (k <= 0 || k % 32)
    throw std::invalid_argument("Q8 rows require a multiple of 32 columns");
  if (nb > 0 && per > 0) {
    q8::PackResidualRows<false><<<nb * per, 256, 0, s>>>(
        x, static_cast<q8::Words*>(qa), qs, k, per, ldt, 2);
    Chk("Q8 residual input packing");
  }
}

void ProjMma(hipStream_t s, const ProjSpec& p, int k, const void* qa,
             const float* qs, int per, float* y, int nb, int ldx, int ldy,
             const float* x) {
  PackedProjection(s,
                   {p, unsigned(k), y, ldy, 0, TinyBlockCount(p), unsigned(nb),
                    x, unsigned(ldx)},
                   qa, qs, per, nb);
}

void GemvMma(hipStream_t s, int k, const void* w, const void* qa,
             const float* qs, float* y, int m, float softcap, int nb) {
  PackedProjection(s, OneMatrix(w, m, k, y, softcap), qa, qs, 1, nb);
}

void MoeRouteGroup(hipStream_t s, ExpertMap map, MoeGroups g) {
  if (map.ids_stride != map.used)
    throw std::invalid_argument("expert group requires contiguous IDs");
  CheckRoute(moe::GroupCompact(
      map.ids, map.pairs, map.experts, g.sorted,
      {nullptr, g.ue, g.ub, g.un, reinterpret_cast<unsigned*>(g.nd),
       std::min(map.pairs, map.experts)},
      s));
}
void MoeGuGrouped(hipStream_t s, int fmt, const void* w, const float* escale,
                  MoeGroups g, ExpertMap map, float* a, int ff, int k,
                  float beta, float lb) {
  moe::ResidualExperts(s, moe::RequireLowBit(fmt), true, w, escale, map, g,
                       nullptr, a, ff, k, nullptr, beta, lb);
  Chk("grouped expert gate/up");
}
void MoeQuantGrouped(hipStream_t s, int fmt, const float* x, int nv, int k,
                     MoeGroups g) {
  const unsigned block_size = moe::ActivationBlock(moe::RequireLowBit(fmt));
  if (k <= 0 || k % block_size)
    throw std::invalid_argument("Invalid grouped activation width");
  if (nv > 0)
    q8::PackResidualRows<true><<<nv, 256, 0, s>>>(
        x, static_cast<q8::Words*>(g.qx), nullptr, k, 1, k, 2);
  Chk("moe_quant_grouped");
}
void MoeDownGrouped(hipStream_t s, int fmt, const void* w, const float* escale,
                    MoeGroups g, ExpertMap map, const float* wts, float* yp,
                    int d, int k) {
  moe::ResidualExperts(s, moe::RequireLowBit(fmt), false, w, escale, map, g,
                       wts, yp, d, k, nullptr, 0, 0);
  Chk("grouped expert down");
}

void MoeDownE(hipStream_t s, int fmt, const void* w, const float* escale,
              const float* a, ExpertMap map, const float* wts, float* yp, int d,
              int k) {
  moe::ResidualExperts(s, moe::RequireLowBit(fmt), false, w, escale, map, {},
                       wts, yp, d, k, a, 0, 0);
  Chk("expert down");
}

// Reads every range of the list so that a later kernel finds it in the
// last-level cache; the loaded values only feed a store that never happens.
void TouchN(hipStream_t s, const TouchList& l, int blocks) {
  if (l.n == 0)
    return;
  ::gufo::hip::elementwise::Prefetch<TouchList>
      <<<blocks, 256, 0, s>>>(l, nullptr);
  Chk("touchn");
}

void Mix(hipStream_t s, const MixJob& j, float eps) {
  if (!::gufo::hip::residual::AttentionMixStateShape(j.n))
    throw std::invalid_argument("unsupported residual mix state shape");
  auto inputs = j;
  if (inputs.has_cr && inputs.nq > 1) {
    // Several query blocks consume the same residual row. Publish its history
    // once before any query reads it.
    ConvResid(s, inputs.cr, inputs.ntok);
    inputs.has_cr = 0;
  }
  ::gufo::hip::residual::
      AttentionMix<<<dim3(j.nq, j.ntok), 256,
                     sizeof(float) * (2 * j.n + kDecodeHiddenStride), s>>>(
          FastResidualInputs{inputs}, j.n, kDecodeHiddenStride, eps);
  Chk("mix");
}
void Rms(hipStream_t s, const NormJobs& j, float eps, int nb) {
  ::gufo::hip::norm::MappedRows<<<dim3(j.n, nb), 256,
                                  kDecodeHiddenStride * sizeof(float), s>>>(
      NormRows{j}, kDecodeHiddenStride, eps);
  Chk("rms");
}
void CtlGate(hipStream_t s, const CtlJobs& j, float eps, int nb) {
  ::gufo::hip::gemm::ProjectionSet<std::extent_v<decltype(j.x)>> jobs{};
  for (int i = 0; i < j.n; ++i)
    jobs.j[i] = {j.x[i],
                 j.msg[i],
                 j.down[i],
                 j.g64[i],
                 unsigned(j.xs[i]),
                 unsigned(j.ms[i]),
                 2 * kDecodeHiddenStride,
                 unsigned(j.gs[i]),
                 kDecodeHiddenStride,
                 kDecodeHiddenStride,
                 64,
                 nullptr,
                 nullptr,
                 bool(j.half)};
  ::gufo::hip::gemm::ProjectNormalized(jobs, j.n, nb, 64, eps, s);
  Chk("ctl_gate");
}
void CtlApplyRms(hipStream_t s, const CtlJobs& j, const NormJobs& nj, float eps,
                 int nb) {
  ::gufo::hip::residual::GatedJobs<std::extent_v<decltype(j.x)>> jobs{};
  for (int i = 0; i < j.n; ++i) {
    const bool normalize = i < nj.n;
    jobs.j[i] = {j.x[i],
                 j.msg[i],
                 j.g64[i],
                 j.gain[i],
                 j.forget[i],
                 j.out[i],
                 normalize ? nj.x[i] : nullptr,
                 normalize ? nj.w[i] : nullptr,
                 normalize ? nj.out[i] : nullptr,
                 nullptr,
                 unsigned(j.xs[i]),
                 unsigned(j.ms[i]),
                 unsigned(j.gs[i]),
                 unsigned(j.os[i]),
                 normalize ? unsigned(nj.xs[i]) : 0,
                 normalize ? unsigned(nj.os[i]) : 0,
                 bool(j.half),
                 bool(j.half)};
  }
  ::gufo::hip::residual::ApplyGated(jobs, j.n, nb, kDecodeHiddenStride, 64, eps,
                                    s);
  Chk("ctl apply rms");
}
void Tiny(hipStream_t s, const TinyJobs& j, int nb) {
  int rows = 0;
  for (int i = 0; i < j.n; ++i)
    rows += j.rows[i];
  ::gufo::hip::gemm::LaunchRowMap(TinyBanks{j}, nb, rows, kDecodeHiddenStride,
                                  s);
  Chk("tiny");
}
void KvPrep(hipStream_t s, const KvPrepArgs& a, int nb) {
  gufo::hip::kv::WriteNormalizedRows<ia::HD, false, true>(
      a, nb, ia::CacheShape(a.slot_stride), s);
  Chk("kvprep");
}
void AttnDecode(hipStream_t s, const AttnArgs& a, int nb) {
  gufo::hip::attention::RelativeDecode<ia::HD, ia::RD>(
      a, ia::AttentionShape(a.slot_stride), nb, s);
  Chk("attention");
}
void AttnReduce(hipStream_t s, const AttnArgs& a, int nb) {
  gufo::hip::attention::RelativeDecode<ia::HD, ia::RD>(
      a, ia::AttentionShape(a.slot_stride), nb, s, true);
  Chk("attention merge");
}
void KvAttnDecode(hipStream_t s, const KvPrepArgs& kv, const AttnArgs& a,
                  int nb) {
  KvPrep(s, kv, nb);
  AttnDecode(s, a, nb);
}
void AttnDecodeRows(hipStream_t s, const AttnArgs& a, int nb) {
  gufo::hip::attention::RelativeDecode<ia::HD, ia::RD>(a, ia::AttentionShape(),
                                                       nb, s);
  Chk("attention rows");
}
void ConvResid(hipStream_t s, const ConvResidArgs& a, int nb) {
  ::gufo::hip::recurrent::ResidualConvKernel<<<
      dim3((kDecodeHiddenStride + 255) / 256, nb), 256, 0, s>>>(
      ResidualConv{a}, kDecodeHiddenStride);
  Chk("conv_resid");
}
void RowsArgmax(hipStream_t s, const float* x, int rows, int n, float* ws,
                int* out) {
  ::gufo::hip::LaunchBatchedGPUArgmax(x, reinterpret_cast<uint32_t*>(out), rows,
                                      n, {ws, size_t(rows) * 128}, s);
  Chk("rows_argmax");
}
void RowsLinearSample(hipStream_t s, const LinearSampleArgs& a) {
  ::gufo::hip::linear_sampling::LinearRows<double> spec{.logits = a.logits,
                                                        .vocab = a.vocab,
                                                        .temp = a.temp,
                                                        .min_p = a.min_p,
                                                        .draw = a.u,
                                                        .workspace = a.ws,
                                                        .out = a.out};
  ::gufo::hip::linear_sampling::SampleRows(spec, a.rows, 64, s);
  Chk("rows_linear_sample");
}
void CommitVerifyConv(hipStream_t s, const SlotEntry* tbl, const float* cap,
                      unsigned visits, int keep, int row0) {
  ::gufo::hip::recurrent::CommitHistory<<<
      dim3((kDecodeConvChannels + 255) / 256, visits), 256, 0, s>>>(
      tbl, cap, keep, row0, kDecodeConvChannels, kVerifyRows);
  Chk("conv_commit");
}
void RouteBuild(hipStream_t s, const int* ids, int p, int e, int* off,
                int* sorted) {
  CheckRoute(moe::BuildBuckets(ids, p, e, 1, reinterpret_cast<unsigned*>(off),
                               sorted, {}, s));
}

// ---------------------------------------------------------------------------------------------
// prefill host API
void CvtF16(hipStream_t s, const float* x, void* h, size_t n) {
  ::gufo::hip::elementwise::Convert(x, static_cast<_Float16*>(h), n, s);
  Chk("cvt_f16");
}

void CheckBf16Exact(hipStream_t s, const float* x, size_t n,
                    unsigned* non_exact) {
  if (n)
    ::gufo::hip::elementwise::PackBf16<true><<<(n + 255) / 256, 256, 0, s>>>(
        reinterpret_cast<const uint32_t*>(x), nullptr, non_exact, n);
  Chk("check_bf16_exact");
}

void F32ToBf16(hipStream_t s, const float* x, void* dst, size_t n) {
  if (n)
    ::gufo::hip::elementwise::PackBf16<false><<<(n + 255) / 256, 256, 0, s>>>(
        reinterpret_cast<const uint32_t*>(x), static_cast<uint16_t*>(dst),
        nullptr, n);
  Chk("f32_to_bf16");
}

void CtlWeightsK4(hipStream_t s, const float* x, void* dst, int rows) {
  const size_t n = size_t(rows) * 64;
  if (n)
    ::gufo::hip::elementwise::PackBf16<false><<<(n + 255) / 256, 256, 0, s>>>(
        reinterpret_cast<const uint32_t*>(x), static_cast<uint16_t*>(dst),
        nullptr, n, 64);
  Chk("ctl_weights_k4");
}

void PadRowsToF32(hipStream_t s, const void* src, int type, int rows,
                  int padded_rows, int cols, float* dst) {
  const size_t total = (size_t)padded_rows * cols;
  const auto launch = [&](const auto* typed) {
    ::gufo::hip::elementwise::Convert<true>(typed, dst, total, s,
                                            size_t(rows) * cols);
  };
  if (!::gufo::hip::gemm::VisitPlainWeightRows(
          static_cast<core::GgmlType>(type),
          [&]<class W> { launch(static_cast<const W*>(src)); }))
    throw std::invalid_argument("invalid padded-row weight format");
  Chk("pad_rows_to_f32");
}

namespace {
template<class Rows>
void HalfGemm(hipStream_t stream, ::gufo::hip::moe::HalfItems items,
              Rows output, int cols, int k, int max_items) {
  if (k <= 0 || k % 32 != 0)
    throw std::runtime_error("Q8 rows require full blocks of 32 weights");
  if (cols > 0 && max_items > 0)
    ::gufo::hip::moe::
        IndexedHalfGemm<<<max_items*((cols + 63) / 64), 256, 0, stream>>>(
            items, output, cols, k, ::gufo::hip::moe::IndexedQ8Weights{});
}
}  // namespace

void GemmDense(hipStream_t s, const void* w, int m, int k, const void* ah,
               float* out, const GemmItems& it) {
  HalfGemm(s,
           {w, static_cast<const _Float16*>(ah), it.nitems, it.item_e,
            it.item_start, it.item_n, nullptr, 0},
           moe::DenseRows{out, m}, m, k, it.max_items);
  Chk("gemm_dense");
}

void MoeRoute(hipStream_t s, ExpertMap map, const float* wts, int tile,
              const MoeWs& ws) {
  if (tile <= 0 || map.ids_stride != map.used)
    throw std::invalid_argument("invalid compact expert row shape");
  const unsigned capacity = moe::BucketCapacity(map.pairs, map.experts, tile);
  CheckRoute(
      moe::BuildBuckets(map.ids, map.pairs, map.experts, tile,
                        reinterpret_cast<unsigned*>(ws.goff), ws.pair,
                        {nullptr, ws.item_e, ws.item_start, ws.item_n,
                         reinterpret_cast<unsigned*>(ws.nitems), capacity},
                        s, nullptr, nullptr, 0, false, map.used, ws.postok, wts,
                        ws.posw, ws.fill));
}

void MoeGuPrefill(hipStream_t s, int fmt, const void* w, const float* escale,
                  const void* ah, void* act16, const MoeWs& ws, ExpertMap map,
                  int max_items, float beta, float lb, int ff, int k) {
  moe::HalfExperts(s, moe::RequireLowBit(fmt), true, w, escale, ah, act16,
                   Packed(ws), map, max_items, ff, k, beta, lb);
  Chk("expert gate/up prefill");
}

void MoeDownPrefill(hipStream_t s, int fmt, const void* w, const float* escale,
                    const void* act16, float* pairs, const MoeWs& ws,
                    ExpertMap map, int max_items, int d, int k) {
  moe::HalfExperts(s, moe::RequireLowBit(fmt), false, w, escale, act16, pairs,
                   Packed(ws), map, max_items, d, k, 0, 0);
  Chk("expert down prefill");
}

void MoeTail(hipStream_t s, const float* pairs, float* state, const float* w,
             float* cur, int t, int c, int used, float scale) {
  moe::CombinedConv(s, pairs, state, w, cur, t, c, used, scale);
  Chk("expert convolution");
}
void MoeTailStateCapture(hipStream_t s, const float* pairs,
                         const float* old_state, float* dst_state, int t, int c,
                         int used) {
  moe::SaveCombinedHistory(s, pairs, old_state, dst_state, t, c, used);
  Chk("expert convolution history");
}

void ConvAdd(hipStream_t s, const float* x, float* state, const float* w,
             float* cur, int t, int c, float scale) {
  moe::CombinedConv(s, x, state, w, cur, t, c, 1, scale);
  Chk("convolution");
}

void AttnPrefill(hipStream_t s, const PrefillAttn& a) {
  if (a.kraw)
    gufo::hip::kv::WriteNormalizedRows<ia::HD, true, true>(a, a.n,
                                                           ia::CacheShape(), s);
  else
    gufo::hip::kv::WriteNormalizedRows<ia::HD, true, false>(
        a, a.n, ia::CacheShape(), s);
  gufo::hip::attention::PrepareRelativeRows<ia::HD, ia::RD>
      <<<(a.n * ia::NH + 3) / 4, 128, 0, s>>>(a, ia::NH);
  gufo::hip::attention::RelativePrefill<ia::HD, ia::RD>(a, ia::AttentionShape(),
                                                        s);
  Chk("attn_prefill");
}

void CtlPrefill(hipStream_t s, const CtlPJobs& jobs, int t, float eps) {
  constexpr auto n = std::extent_v<decltype(jobs.j)>;
  ::gufo::hip::gemm::ProjectionSet<n> proj{};
  ::gufo::hip::residual::GatedJobs<n> apply{};
  for (int i = 0; i < jobs.n; ++i) {
    const auto& j = jobs.j[i];
    proj.j[i] = {j.x,
                 j.msg,
                 j.down,
                 j.g64,
                 unsigned(j.ldx),
                 unsigned(j.ldm),
                 2 * kDecodeHiddenStride,
                 64,
                 kDecodeHiddenStride,
                 kDecodeHiddenStride,
                 64,
                 j.xinv,
                 j.minv,
                 bool(j.half)};
    const bool packed = j.nw && j.half;
    apply.j[i] = {j.x,
                  j.msg,
                  j.g64,
                  packed ? j.gain4 : j.gain,
                  packed ? j.forget4 : j.forget,
                  j.nw ? nullptr : j.out,
                  nullptr,
                  j.nw,
                  j.nout,
                  static_cast<_Float16*>(j.nout16),
                  unsigned(j.ldx),
                  unsigned(j.ldm),
                  64,
                  kDecodeHiddenStride,
                  kDecodeHiddenStride,
                  kDecodeHiddenStride,
                  bool(j.half),
                  packed};
  }
  ::gufo::hip::gemm::ProjectNormalized(proj, jobs.n, t, 64, eps, s);
  ::gufo::hip::residual::ApplyGated(apply, jobs.n, t, kDecodeHiddenStride, 64,
                                    eps, s);
  Chk("ctl_prefill");
}

void RouterPrefill(hipStream_t s, const void* w, const float* x, float* logits,
                   int t, int experts, int k, bool half) {
  if (half)
    ::gufo::hip::gemm::LaunchRows(static_cast<const hip_bfloat16*>(w), x,
                                  logits, t, experts, k, k, experts, s);
  else
    ::gufo::hip::gemm::LaunchRows(static_cast<const float*>(w), x, logits, t,
                                  experts, k, k, experts, s);
  Chk("router_prefill");
}

void SkinnyPrefill(hipStream_t s, const float* x, int ldx, const float* w,
                   int rows, float* out, int ldo, int t) {
  ::gufo::hip::gemm::LaunchRows(w, x, out, t, rows, kDecodeHiddenStride, ldx,
                                ldo, s);
  Chk("skinny_prefill");
}

}  // namespace gufo::models::inkling2::fast
